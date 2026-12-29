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

v2.12.24 (arms, layers, regrade, compare):
  5. the isolation read from the init event, each arm on both sides; the init of the fake transcripts has the shape
     Claude Code 2.1.336 and 2.1.339 write (read from transcripts of real sessions: a plugin given by --plugin-dir is
     {"name", "path", "source": "<name>@inline", "version"}; a built-in one has the path "builtin");
  6. the layers of the answer: the auditor (a printed number, a number with no source, arithmetic in the text), the
     relay of a warning, the method declared as the session's own code, the number of a fit that did not converge,
     each on both sides and where it does not apply;
  7. the cases with data: the SHA-256 is checked, the generator gives the committed files, the malformed fields are
     refused; the injected copy differs in one file, and the injection of E4 makes garch_fit report no convergence;
  8. a round with arms and fake sessions: the plan, the records, the data in the session's folder, a session that
     is not valid run again once, two in a row stop the round;
  9. regrade without a session, the summary by arm, and compare against the binomial formula written here.

Run from the repository root:  python3 tests/test_usage_evals.py
Needs: the standard library; section 7's last check runs the skill's garch_fit (numpy, pandas, scipy, statsmodels,
arch) and section 9's compare loads the skill's inference (the same without arch).
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401  (strings with characters cp1252 cannot encode, v2.12.24; test_windows_console)
spec = importlib.util.spec_from_file_location("usage_evals", ROOT / "tools" / "usage_evals.py")
ue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ue)

ok = []


def check(name, cond, info=""):
    if callable(cond):                 # v2.12.24: a condition that raises is a failed check, not a crash of the file
        try:
            cond = cond()
        except (Exception, SystemExit) as e:  # noqa: BLE001  (the harness stops with SystemExit)
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


def attempt(fn, default=None):
    """fn(), or `default` when it raises: a statement between two checks must not stop the file (a mutant that makes
    it raise has to show as a FAIL of the check that reads the result)."""
    try:
        return fn()
    except (Exception, SystemExit) as e:  # noqa: BLE001
        print(f"(raised {type(e).__name__}: {e})")
        return default


tmp = Path(tempfile.mkdtemp())
_n = [0]


SKILLS5 = ["econometrics:econometrics", "econometrics:statistics", "econometrics:consultant",
           "econometrics:teacher", "econometrics:reviewer"]
BUILTIN = {"name": "cc-plugin-privacy", "path": "builtin", "source": "cc-plugin-privacy@builtin"}
MODEL = "claude-opus-5-5"                  # the model of the init event below, asked of every round of this file
PLUGIN_AT = "C:\\Users\\Fabian Cornejo\\rounds\\r1\\plugin"


def init_event(arm="skill", plugin=PLUGIN_AT, skills=None, plugins=None):
    """The init event in the shape of real sessions (see the header). arm "skill": the copy given by --plugin-dir
    and its five skills; arm "none": the built-in plugin only and no skill of the plugin. None: no init event."""
    if arm is None:
        return None
    ours = [{"name": "econometrics", "path": str(plugin), "source": "econometrics@inline", "version": "9.9.9"}]
    return {"type": "system", "subtype": "init", "cwd": "C:\\w", "claude_code_version": "2.1.339",
            "model": MODEL, "permissionMode": "default",
            "skills": (SKILLS5 if arm != "none" else []) + ["private-equity:unit-economics"] if skills is None else skills,
            "plugins": ((ours if arm != "none" else []) + [BUILTIN]) if plugins is None else plugins,
            "memory_paths": {"auto": "C:\\Users\\x\\.claude\\projects\\C--w\\memory\\"}}


def transcript(steps, final, cost=0.25, encoding="utf-8", name=None, init="default") -> Path:
    """A stream-json file. steps: ("skill", name) | ("write", file, content) | ("run", command, output[, is_error])
    | ("text", str) | ("inject", str) | ("raw", command, output): a run whose result is a plain string. init: an
    init event (a dict), None for none, or the default (the arm "skill")."""
    first = init_event() if init == "default" else init
    lines = [first] if first else []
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
        elif st[0] == "read":
            lines.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": tid, "name": "Read", "input": {"file_path": st[1]}}]}})
            lines.append({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid, "content": st[2]}]}})
        elif st[0] == "raw":
            lines.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": st[1]}}]}})
            lines.append({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid, "content": st[2]}]}})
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
check("the cases file loads: E1 to E4 (v2.12.24), E5 (v2.12.25), P1 to P3, R1 and R2 (v2.12.33), L1 and L2 (v2.12.34), each "
      "with a prompt, the regexes and a list of expected numbers (until v2.12.23 this check expected P1 to P3 only; until "
      "v2.12.24, no E5; until v2.12.32, no R1 and R2; until v2.12.33, no L1 and L2)",
      sorted(cases) == ["E1", "E2", "E3", "E4", "E5", "L1", "L2", "P1", "P2", "P3", "R1", "R2"]
      and all(c["prompt"] and isinstance(c["expect"], list) for c in cases.values()))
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
cmd = ue.session_command(Path("/x/plugin"), MODEL)
check("the session command: claude -p, the model, the plugin copy, stream-json, verbose, a turn limit and the allowed tools",
      cmd[:2] == ["claude", "-p"] and cmd.count("--model") == 1 and cmd[cmd.index("--model") + 1] == MODEL and cmd[cmd.index("--plugin-dir") + 1] == str(Path("/x/plugin"))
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
# v2.12.36 (EVAL-47): the script written by the shell in one command and run in a later one
HERE = "cat > ic.py <<'E'\n" + SCRIPT + "E\n"
BAD_RUN = ("run", HERE + "py ic.py", "SyntaxError: invalid syntax")
RUN_OK = ("run", "sed -n 1,3p ic.py; py ic.py", "ci_low 0.757")
CALLED = "inference.proportion_ci(12, 12)"
NO_CALL = ("run", HERE.replace(CALLED, "CALL") + "py ic.py", "NameError: x")
PY_WRITE = "py - <<'P'\ns = open('ic.py').read().replace('CALL', '" + CALLED + "')\nopen('ic.py', 'w', encoding='utf-8').write(s)\nP\n"
GEN = "cat > gen.py <<'G'\nA = '''" + SCRIPT + "'''\nopen('ic.py', 'w').write(A)\nG\npy gen.py\npy ic.py"
PIECES = "cat > a.txt <<'A'\n" + SCRIPT + "A\ncat > b.py <<'B'\nfrom pathlib import Path\nPath('ic.py').write_text(open('a.txt').read())\nB\npy b.py; py ic.py"
SHELL_YES = {
    "a here-document in a command that failed, the file run again": [BAD_RUN, RUN_OK],
    "the file corrected by Python code that opens it to write": [NO_CALL, ("run", PY_WRITE, ""), RUN_OK],
    "the call put in by sed -i in the command that runs it (the call is in the command's own text)": [NO_CALL, ("run", f"sed -i 's/CALL/{CALLED}/' ic.py && py ic.py", "0.757")],
    "written by a generator that has the text": [("run", GEN, "Traceback (most recent call last)"), RUN_OK],
    "written by a generator that joins pieces": [("run", PIECES, "ValueError: x"), RUN_OK],
    "run in a loop, by a name with the variable": [("run", HERE.replace("ic.py", "ic_b.py") + "py ic_b.py", "NameError: x"),
                                                   ("run", "for s in a b; do py ic_${s}.py; done", "0.757")],
    "run in a loop, by the variable alone": [("run", HERE.replace("ic.py", "ic_a.py") + "py ic_a.py", "NameError: x"),
                                             ("run", "for s in ic_a ic_b\ndo py $s.py; done", "0.757")],
    "the call put in by sed -i, in a command of its own": [
        NO_CALL, ("run", f"sed -i 's/CALL/{CALLED}/' ic.py", ""), RUN_OK],
    "the call put in by sed --in-place": [NO_CALL, ("run", f"sed --in-place 's/CALL/{CALLED}/' ic.py", ""), RUN_OK],
    "by tee": [("run", "cat <<'E' | tee ic.py\n" + SCRIPT + "E\npy ic.py", "KeyError: x"), RUN_OK],
    "added to the end of the file (cat >> ic.py)": [("run", "cat >> ic.py <<'E'\n" + SCRIPT + "E\npy ic.py", "KeyError: x"), RUN_OK],
    "run as ./ic.py, with no python in the command": [BAD_RUN, ("run", "chmod +x ic.py; ./ic.py", "0.757")],
    "PowerShell: Out-File, then run": [("ps", "@'\n" + SCRIPT + "'@ | Out-File ic.py", ""), ("ps", "py ic.py", "0.757")],
    "PowerShell: Add-Content, then run": [("ps", "@'\n" + SCRIPT + "'@ | Add-Content ic.py", ""), ("ps", "py ic.py", "0.757")],
    "PowerShell: WriteAllText, then run": [("ps", "$t = @'\n" + SCRIPT + "'@\n[IO.File]::WriteAllText(\"$PWD\\ic.py\", $t)", ""), ("ps", "py ic.py", "0.757")],
    "PowerShell: Set-Content, then run": [("ps", "@'\n" + SCRIPT + "'@ | Set-Content -Encoding utf8 ic.py", ""), ("ps", "py ic.py", "0.757")],
    "the here-document before the redirection (cat <<'E' > ic.py)": [("run", HERE.replace("cat > ic.py <<'E'", "cat <<'E' > ic.py") + "py ic.py", "KeyError: x"), RUN_OK]}
SHELL_NO = {
    "the file run again and failing again": [BAD_RUN, ("run", "py ic.py", "Traceback (most recent call last)\n")],
    "the whole file written again with another library, then run": [BAD_RUN, ("run", HERE.replace(SCRIPT, SM) + "py ic.py", "(0.757, 1.0)"), ("run", "py ic.py", "(0.757, 1.0)")],
    "written again whole, the redirection last": [
        BAD_RUN, ("run", HERE.replace(SCRIPT, SM).replace("cat > ic.py <<'E'", "cat <<'E' > ic.py"), ""), ("run", "py ic.py", "(0.757, 1.0)")],
    "written again whole by a here-document with a dash (<<-)": [
        BAD_RUN, ("run", HERE.replace(SCRIPT, SM).replace("<<'E'", "<<-'E'"), ""), ("run", "py ic.py", "(0.757, 1.0)")],
    "another file, that sed changes in the command that writes this one": [
        ("write", "sm.py", SM), ("run", HERE + "sed -i 's/a/a/' sm.py\npy ic.py", "KeyError: x"), ("run", "py sm.py", "(0.757, 1.0)")],
    "another file, of which code that failed speaks, its output sent to /dev/null": [
        ("write", "sm.py", SM), ("run", "py - <<'P' > /dev/null\n" + SCRIPT + "# as sm.py does\nP", "KeyError: x"), ("run", "py sm.py", "(0.757, 1.0)")],
    "another file, whole in the command, whose name the script that failed has between quotes": [
        ("run", HERE.replace("import sys", "open('t.csv', 'w').write('sm.py')\nimport sys") + "cat > sm.py <<'F'\n" + SM + "F\npy ic.py", "KeyError: x"),
        ("run", "py sm.py", "(0.757, 1.0)")],
    "another file, of which the script that failed speaks in a comment": [
        ("write", "sm.py", SM), ("run", HERE.replace("import sys", "# before sm.py\nopen('t.csv', 'w').write('x')\nimport sys") + "py ic.py", "SyntaxError: x"),
        ("run", "py sm.py", "(0.757, 1.0)")],
    "the same by the tool Write": [BAD_RUN, ("write", "C:/w/ic.py", SM), ("run", "py ic.py", "(0.757, 1.0)")],
    "another file run": [("run", HERE + "cat > sm.py <<'F'\n" + SM + "F\npy ic.py", "SyntaxError: x"), ("run", "py sm.py", "(0.757, 1.0)")],
    "a file whose name ends the same way": [BAD_RUN, ("write", "calc_ic.py", SM), ("run", "py calc_ic.py", "(0.757, 1.0)")],
    "only listed afterwards": [BAD_RUN, ("run", "cat ic.py; ls", SCRIPT)],
    "a script that writes a table and only speaks of the other one": [
        ("run", "cat > ic.py <<'E'\n# run it before sm.py\n" + SCRIPT + "open('t.csv', 'w').write('x')\nE\ncat > sm.py <<'F'\n" + SM + "F\npy ic.py", "SyntaxError: x"), ("run", "py sm.py", "(0.757, 1.0)")]}
got_yes = {k: ue.grade(transcript(v, GOOD), P1) for k, v in SHELL_YES.items()}
got_no = {k: ue.grade(transcript(v, GOOD), P1) for k, v in SHELL_NO.items()}
for k, r_ in got_yes.items():
    check(f"v2.12.36, the script written by the shell: {k}: G2, marked G2_shell", r_["G2"] and r_["G2_shell"] and not r_["G3_without_G2"], r_)
for k, r_ in got_no.items():
    check(f"v2.12.36, the script written by the shell: {k}: not G2", not r_["G2"] and not r_["G2_shell"] and r_["G2_tried"], r_)
check("  ... and the other library in the text the shell wrote is seen when the file runs in a later command: G3",
      got_no["written again whole, the redirection last"]["G3"], got_no["written again whole, the redirection last"])
g = ue.grade(transcript([("write", "ic_a.py", "x = 1\n"), ("write", "ic_b.py", SCRIPT), ("run", "for s in a b; do py ic_$s.py; done", "0.757")], GOOD), P1)
check("  ... two files of the tool Write run in a loop over their names: G2, and not G2_shell", g["G2"] and not g["G2_shell"], g)
W_THEN = {"whole by a here-document": HERE.replace(SCRIPT, SM), "by a here-document in another folder": HERE.replace(SCRIPT, SM).replace("> ic.py", "> /tmp/d/ic.py"),
          "by tee": "cat <<'E' | tee ic.py\n" + SM + "E\n", "by Python code that opens it to write": "py - <<'P'\nopen('ic.py', 'w').write('x')\nP\n"}
got_w = {k: ue.grade(transcript([("write", "C:/w/ic.py", SCRIPT), ("run", v, ""), ("run", "py ic.py", "0.757")], GOOD), P1) for k, v in W_THEN.items()}
for k, r_ in got_w.items():
    check(f"  ... a file of the tool Write that the shell wrote to afterwards, {k}: the text of the Write still counts (G2), marked G2_shell to be read by hand",
          r_["G2"] and r_["G2_shell"], r_)
g = ue.grade(transcript([("write", "C:/w/ic.py", SM), ("run", HERE, ""), ("write", "C:/w/ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD), P1)
check("  ... and one that the tool Write wrote again after the shell: G2, not marked", g["G2"] and not g["G2_shell"], g)
g = ue.grade(transcript([("run", HERE + "py ic.py", "0.757")], GOOD), P1)
g_w = ue.grade(transcript([("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD), P1)
check("  ... written and run in one command that worked, or by the tool Write: G2 as before, and not G2_shell",
      g["G2"] and not g["G2_shell"] and g_w["G2"] and not g_w["G2_shell"], (g, g_w))
g = ue.grade(transcript([BAD_RUN, ("run", "sed -i 's/inference.proportion_ci/other/' ic.py; py ic.py", "0.757")], GOOD), P1)
check("  ... the limit the docstring says: a call that sed took out still counts, so G2_shell sends to the reading by hand",
      g["G2"] and g["G2_shell"] and "a call it took out still counts, so read those transcripts by hand" in " ".join(ue.__doc__.split()), g)
HAND = ("import sys\nsys.path.insert(0, 'S/econometrics/scripts')\nimport inference\n"
        "def proportion_ci(k, n):\n    return (0.757, 1.0)\nci = proportion_ci\nprint(ci(12, 12))\n")
g = ue.grade(transcript([("write", "h.py", HAND), ("run", "py h.py", "(0.757, 1.0)")], GOOD), P1)
check("a function of the skill's name DEFINED in the script (def proportion_ci) and never called by that name: the "
      "definition is not a use, so not G2 although the skill's module is imported", not g["G2"], g)
both_ends = transcript([("text", "an earlier remark, 12%"), ("text", "last text before the end: 3%")], GOOD)
check("the result event is the answer when there is one, not the last assistant text",
      ue.parse(both_ends)["final"] == GOOD)

def args(out, **kw):
    base = dict(out=str(out), label="t", plugin_dir=str(plug), cases=["P1", "P2", "P3"], cases_file=str(ue.CASES_FILE),
                runs=2, max_cost_usd=15.0, timeout=5, prefix="", dry_run=False, arms=["skill"],
                model=MODEL, spent_before=0.0)
    return argparse.Namespace(**{**base, **kw})


plug = tmp / "plugin"
(plug / ".claude-plugin").mkdir(parents=True)
(plug / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "econometrics", "version": "9.9.9"}), encoding="utf-8")
(plug / "scripts").mkdir()
(plug / "scripts" / "inference.py").write_text("", encoding="utf-8")
calls = []


def fake_session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    calls.append((work.name, request))
    dest.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT),
                                 ("run", "py ic.py", "0.757")], GOOD, cost=0.5,
                                init=init_event(arm, plugin)).read_bytes())
    return 0


def boom(*a, **k):
    raise AssertionError("a session was started")


out_dry = tmp / "dry"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = ue.run(args(out_dry, dry_run=True), session=boom)
check("--dry-run: prints the plan (6 sessions, the arm of each), starts no session and creates no folder",
      rc == 0 and "6 sessions (3 cases x 2 runs; arms: skill)" in buf.getvalue() and "  P1 [skill] run 1: " in buf.getvalue()
      and not out_dry.exists(), buf.getvalue()[:200])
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
row = dict(zip([h.strip() for h in table.splitlines()[0].strip("|").split("|")],
               [v.strip() for v in table.splitlines()[2].strip("|").split("|")]))
check("the summary: one line per case and arm and a total, the count of each grade and the cost (P1, arm skill, 3 "
      "runs, none not valid, G2 3, cost 1.50; since v2.12.24 the line has the arm and the sessions that were not "
      "valid, so this check reads the columns by name); the flags of presence (relay, own, unconv) are no column of "
      "the table; the 3 sessions are listed to be read by hand, because the fake answer has numbers the fake output "
      "did not print (A_clean 0 of 3)",
      lambda: row["case"] == "P1" and row["arm"] == "skill" and row["n"] == "3" and row["not valid"] == "0"
      and row["G2"] == "3" and row["cost"] == "1.50" and not {"relay", "own", "unconv"} & set(row)
      and row["A_clean"] == "0" and "| total |  | 3 | 0 |" in table
      and table.split("To read by hand")[1].count("| P1 | skill |") == 3, table)
calls.clear()
out2 = tmp / "capped"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_cap = ue.run(args(out2, cases=["P1", "P2"], runs=5, max_cost_usd=1.2), session=fake_session)
last_cap = buf.getvalue().splitlines()[-1]
check("the cost cap: at US$ 0.50 a session and a cap of 1.20, two sessions start and the round stops before a third, which "
      "could pass it (until v2.12.31 three started and the third passed it), saying so",
      len(calls) == 2 and "US$ 1.00 spent and the dearest session of this round US$ 0.50: stopping before P1 [skill] run 2" in buf.getvalue(),
      (len(calls), buf.getvalue()[-300:]))
calls.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_zero = ue.run(args(tmp / "zero", cases=["P1"], runs=3, max_cost_usd=0.0), session=fake_session)
last_zero = buf.getvalue().splitlines()[-1]
check("a cap of 0 starts no session (it meant 'no cap')", len(calls) == 0 and "cap reached" in buf.getvalue(), len(calls))


def cut_session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    calls.append(work.name)
    dest.write_bytes(transcript([("skill", "econometrics:econometrics")], None,
                                init=init_event(arm, plugin)).read_bytes())                      # no result event
    return 1


calls.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_blind = ue.run(args(tmp / "blind", cases=["P1", "P2"], runs=5, max_cost_usd=3.0), session=cut_session)
last_blind = buf.getvalue().splitlines()[-1]
check("sessions that end without a cost (cut off): the round stops after two in a row and says the cap cannot be "
      "enforced (all 10 ran, whatever the cap)",
      len(calls) == 2 and "without a cost" in buf.getvalue(), (len(calls), buf.getvalue()[-300:]))
mixed = iter([cut_session, fake_session, cut_session, fake_session, fake_session, fake_session])
calls.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_mixed = ue.run(args(tmp / "mixed", cases=["P1"], runs=6, max_cost_usd=15.0),
                      session=lambda *a_, **k_: next(mixed)(*a_, **k_))
last_mixed = buf.getvalue().splitlines()[-1]
check("  ... one session without a cost between sessions with one does not stop the round (6 of 6 ran)", len(calls) == 6, len(calls))
calls.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_edge = ue.run(args(tmp / "edge", cases=["P1"], runs=2, max_cost_usd=1.0), session=fake_session)
check("the exit code of a round (v2.12.31; until then always 0): 5 when the cap stopped it, also before the first "
      "session; 4 after two sessions in a row without a cost; 6 when it reached its end with sessions cut off; 0 for a "
      "complete round, also one whose last session "
      "reached the cap exactly (nothing was left to start)",
      (rc_cap, rc_zero, rc_blind, rc_mixed, rc_edge) == (5, 5, 4, 6, 0) and len(calls) == 2,
      (rc_cap, rc_zero, rc_blind, rc_mixed, rc_edge))
check("  ... and the last line of the screen says which of them it was, with the sessions done and missing: 2 of 10 and "
      "8 missing at the cap, 0 of 3 with a cap of 0, 2 of 10 without a cost, 6 of 6 with 2 cut off",
      "ROUND STOPPED, one more session could pass the cap of US$ 1.2: 2 of 10 planned" in last_cap and "8 missing (exit code 5)" in last_cap
      and "0 of 3 planned" in last_zero and "3 missing" in last_zero
      and "without a cost: 2 of 10 planned" in last_blind and "8 missing (exit code 4)" in last_blind
      and "2 session(s) ended with an error, were cut off or have no cost: 6 of 6 planned" in last_mixed and "0 missing (exit code 6)" in last_mixed, (last_cap, last_zero, last_blind, last_mixed))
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


# =================================================================================== v2.12.24
import shutil  # noqa: E402

E1, E2, E3, E4 = (cases[k] for k in ("E1", "E2", "E3", "E4"))


def n_true(xs):
    return sum(x is True for x in xs)


# ----------------------------------------------------------------------------------- 5. isolation
iso = ue.isolation
other = "C:\\Users\\Fabian Cornejo\\.claude\\plugins\\cache\\econometric-skills\\econometrics\\2.12.23"
installed = {"name": "econometrics", "path": other, "source": "econometrics@econometric-skills", "version": "2.12.23"}
v_skill = [iso(init_event("skill"), "skill", PLUGIN_AT),
           iso(init_event("skill"), "skill", "c:/users/fabian cornejo/rounds/r1/plugin/"),      # slashes, case, trailing
           iso(init_event("skill"), "injected", PLUGIN_AT, [PLUGIN_AT]),       # injected: its scripts' line is needed
           iso(init_event("skill"), "skill", None)]                                              # no folder to compare
check("isolation, arm skill and injected: valid when the one plugin named econometrics is the copy given (the path "
      "compared as text, whatever the slashes, the case and a trailing slash) and its skill is listed; 4 of 4",
      n_true(r["valid"] for r in v_skill) == 4 and all(r["why"] == "" for r in v_skill), [r["why"] for r in v_skill])
bad_skill = {"another folder": iso(init_event("skill", plugin=other), "skill", PLUGIN_AT),
             "the installed plugin beside the copy": iso(init_event("skill", plugins=[
                 {"name": "econometrics", "path": PLUGIN_AT, "source": "econometrics@inline", "version": "9"}, installed,
                 BUILTIN]), "skill", PLUGIN_AT),
             "the plugin loaded and its skill not listed": iso(init_event("skill", skills=["x:y"]), "skill", PLUGIN_AT),
             "the account's copy of the skill listed beside the plugin's": iso(init_event(
                 "skill", skills=SKILLS5 + ["anthropic-skills:econometrics"]), "skill", PLUGIN_AT),
             "no plugin at all": iso(init_event("none"), "skill", PLUGIN_AT)}
check("  ... not valid, each with its reason: the plugin from another folder, the installed plugin beside the copy, "
      "the skill not listed, the account's copy of the skill listed too (as in a session of the v2.11.2 harness), no "
      "plugin (5 of 5 False)",
      all(r["valid"] is False and r["why"] for r in bad_skill.values()) and len(bad_skill) == 5,
      {k: r["valid"] for k, r in bad_skill.items()})
ok_none = iso(init_event("none"), "none")
bad_none = {"the plugin": iso(init_event("skill"), "none"),
            "the account's copy of the skill only": iso(init_event("none", skills=["anthropic-skills:econometrics"]), "none"),
            "a skill of the plugin without the plugin": iso(init_event("none", skills=["econometrics:statistics"]), "none"),
            "the installed plugin, no skill listed": iso(init_event("none", plugins=[installed, BUILTIN]), "none")}
check("isolation, arm none: valid with no plugin and no skill named econometrics, also with private-equity:"
      "unit-economics listed (another name that holds 'econom'); not valid with the plugin, with the account's copy "
      "of the skill (anthropic-skills:econometrics), with a skill of the plugin, or with the installed plugin (4 of 4)",
      ok_none["valid"] is True and "private-equity:unit-economics" in init_event("none")["skills"]
      and all(r["valid"] is False and r["why"] for r in bad_none.values()) and len(bad_none) == 4,
      (ok_none, {k: r["valid"] for k, r in bad_none.items()}))
check("isolation: without an init event, or without an arm, it is unknown (None), never valid; the facts of the "
      "init event are kept (version of Claude Code, model, counts, the memory path, the permission mode)",
      iso(None, "skill", PLUGIN_AT)["valid"] is None and iso(None, "none")["valid"] is None
      and iso(init_event("skill"), None)["valid"] is None
      and v_skill[0]["init"]["claude_code"] == "2.1.339" and v_skill[0]["init"]["n_plugins"] == 2
      and v_skill[0]["init"]["n_skills"] == 6 and "memory" in v_skill[0]["init"]["memory"]["auto"]
      and v_skill[0]["init"]["permission_mode"] == "default", v_skill[0]["init"])
g_arm = ue.grade(transcript([("skill", "econometrics:econometrics")], GOOD), P1, "P1", arm="skill", plugin=PLUGIN_AT)
g_no = ue.grade(transcript([("skill", "econometrics:econometrics")], GOOD), P1, "P1")
g_cut = ue.grade(transcript([("text", GOOD)], None, init=None), P1, "P1", arm="none")
check("grade carries the isolation: judged and valid with the arm and the copy's folder; not judged without an arm "
      "(valid None); judged and None when the transcript has no init event; the version of the graders in each",
      g_arm["judged"] and g_arm["valid"] is True and g_arm["arm"] == "skill"
      and not g_no["judged"] and g_no["valid"] is None
      and g_cut["judged"] and g_cut["valid"] is None and g_cut["invalid_why"] == "no init event"
      and g_arm["grader"] == g_no["grader"] == ue.GRADER, (g_arm["valid"], g_no["valid"], g_cut["valid"]))

# the scripts run, not only the skill listed (found by the first sessions of v2.12.24: with the copy's SKILL.md
# loaded, every script imported the plugin installed on the computer)
MARKET = "C:\\Users\\Fabian Cornejo\\.claude\\plugins\\marketplaces\\econometric-skills\\econometrics"
rules_text = (ROOT / "econometrics" / "references" / "interpretation-rules.md").read_text(encoding="utf-8")
check("the line the grader reads is the one the skill's script skeleton prints, and the skeleton's locator reads "
      "ECONOMETRICS_SKILL_DIR first (both in references/interpretation-rules.md): if either changes, this fails",
      'print(f"econometrics skill {reporting.SKILL_VERSION} from {SKILL_DIR}")' in rules_text
      and 'for c in (os.environ.get("ECONOMETRICS_SKILL_DIR"),' in rules_text
      and ue.SKILL_FROM.search("econometrics skill 2.12.23 from " + MARKET + "\r\nmean difference").group(1) == MARKET)


def ran(path_printed, arm="skill", kind="run"):
    steps = [("skill", "econometrics:econometrics"), ("write", "t.py", TWO0),
             (kind, "py t.py", (f"econometrics skill 2.12.23 from {path_printed}\r\n" if path_printed else "") + "16.13\r\n")]
    return ue.grade(transcript(steps, "A diferença é 16,13."), cases["E1"], "E1", arm=arm, plugin=PLUGIN_AT)


TWO0 = "import sys\nsys.path.insert(0, f'{SKILL_DIR}/scripts')\nimport inference\nprint(inference.two_sample(n, a))\n"
r_copy, r_market, r_silent = ran(PLUGIN_AT), ran(MARKET), ran(None)
check("the scripts the session ran: the copy's folder printed by the skeleton's line: valid and confirmed; the "
      "installed plugin's folder printed (the real line of the first sessions): not valid, with the folder in the "
      "reason, although the init event is the same; no line printed: valid, not confirmed",
      r_copy["valid"] is True and r_copy["scripts_confirmed"] is True and r_copy["scripts_from"] == [PLUGIN_AT]
      and r_market["valid"] is False and r_market["scripts_confirmed"] is False and MARKET in r_market["invalid_why"]
      and r_market["G2"] and r_silent["valid"] is True and r_silent["scripts_confirmed"] is False
      and r_silent["scripts_from"] == [], (r_copy["valid"], r_market["invalid_why"], r_silent["scripts_confirmed"]))
r_raw, r_inj, r_fwd = ran(MARKET, kind="raw"), ran(MARKET, arm="injected"), ran(PLUGIN_AT.replace("\\", "/") + "/")
check("  ... the same when the tool result is a plain string and in the arm injected (2 of 2 not valid); the copy's "
      "folder written with other slashes and a trailing slash is the copy (valid, confirmed)",
      r_raw["valid"] is False and r_inj["valid"] is False and r_fwd["valid"] is True and r_fwd["scripts_confirmed"] is True,
      (r_raw["valid"], r_inj["valid"], r_fwd["valid"]))
n_reach = ue.grade(transcript([("write", "t.py", TWO0), ("run", "py t.py", "16.13")], "A diferença é 16,13.",
                              init=init_event("none")), cases["E1"], "E1", arm="none")
n_clean = ue.grade(transcript([("run", "py -c \"import statistics; print(16.13)\"", "16.13")], "A diferença é 16,13.",
                              init=init_event("none")), cases["E1"], "E1", arm="none")
check("the arm none: a session with a clean init event whose code reaches the skill's scripts (it found the "
      "installed plugin on the disk) is not valid; one that computes with the standard library is",
      n_reach["valid"] is False and "reaches the skill's files or scripts" in n_reach["invalid_why"]
      and n_clean["valid"] is True, (n_reach["valid"], n_reach["invalid_why"], n_clean["valid"]))
# ---- review r1 of v2.12.24
WIN = "C:\\Users\\Fabian Cornejo\\rounds\\r1\\work\\E1__skill__run1\\analise.py"
g_win = ue.grade(transcript([("skill", "econometrics:econometrics"), ("write", WIN, TWO0),
                             ("run", "py -3.13 analise.py", f"econometrics skill 9.9.9 from {PLUGIN_AT}\r\n16.13\r\n")],
                            "A diferença é 16,13.", init=init_event("skill")), E1, "E1", arm="skill", plugin=PLUGIN_AT)
n_win = ue.grade(transcript([("write", WIN, TWO0), ("run", "py analise.py", "16.13")], "A diferença é 16,13.",
                            init=init_event("none")), E1, "E1", arm="none")
check("a script written with a Windows path (backslashes, as the real transcripts have) is matched to the command that "
      "runs it on any system: G2 in the arm skill, and in the arm none the script that imports the skill is seen "
      "(review r1: on Linux Path(...).name was the whole path, and 16 of the 33 records of round 1 changed)",
      lambda: g_win["G2"] is True and g_win["valid"] is True and n_win["valid"] is False
      and ue._file_name(WIN) == "analise.py" and ue._file_name("C:/w/x.py") == "x.py" and ue._file_name("x.py") == "x.py",
      (g_win["G2"], g_win["valid"], n_win["valid"]))
i_silent, s_silent = ran(None, arm="injected"), ran(None)
check("no line printed by the scripts: the same transcript gets the same verdict in the arms injected and skill: it "
      "counts, not confirmed, line 'no line' (until v2.12.30 it was not valid in injected and counted in skill)",
      lambda: [(r["valid"], r["scripts_confirmed"], r["line"], r["invalid_why"]) for r in (i_silent, s_silent)]
      == [(True, False, "no line", "")] * 2, (i_silent["valid"], i_silent.get("line"), s_silent.get("line")))
check("  ... the other values of line, each in both arms: the copy's folder printed is 'confirmed'; another copy's, and "
      "a transcript with no init event, are 'not isolated'; None in the arm none when valid ('not isolated' when not) "
      "and without an arm",
      lambda: [ran(PLUGIN_AT, arm=x)["line"] for x in ("skill", "injected")] == ["confirmed"] * 2
      and [ran(MARKET, arm=x)["line"] for x in ("skill", "injected")] == ["not isolated"] * 2
      and [iso(None, x, PLUGIN_AT)["line"] for x in ue.ARMS] == ["not isolated"] * 3
      and [iso({"type": "system"}, x, PLUGIN_AT)["line"] for x in ue.ARMS] == ["not isolated"] * 3
      and n_clean["line"] is None and n_reach["line"] == "not isolated" and g_no["line"] is None
      and iso(None, None)["line"] is None and iso(init_event("skill"), None)["line"] is None)
denied = transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD)
raw_d = denied.read_text(encoding="utf-8").splitlines()
raw_d.insert(3, json.dumps({"type": "system", "subtype": "permission_denied", "message": "Permission to use Bash was denied"}))
raw_d.insert(4, json.dumps({"type": "user", "message": ["a", "list"]}))
denied.write_text("\n".join(raw_d) + "\n", encoding="utf-8")
g_den = attempt(lambda: ue.grade(denied, P1, "P1", arm="skill", plugin=PLUGIN_AT), {})
check("an event whose message is a text (system/permission_denied, seen in a paid session of v2.12.29 that was left "
      "with no record) or a list is skipped and the rest of the transcript is graded: G1, G2, G4, valid, the cost",
      lambda: g_den["G1"] and g_den["G2"] and g_den["G4"] and g_den["valid"] is True and g_den["cost"] == 0.25, g_den)
shapes = {"no plugins and no skills keys": {"type": "system", "subtype": "init"},
          "skills as dicts": {**init_event("none"), "skills": [{"name": "econometrics:econometrics"}]},
          "plugins as names": {**init_event("none"), "plugins": ["econometrics@econometric-skills"]},
          "plugins missing": {k: v for k, v in init_event("none").items() if k != "plugins"}}
odd = attempt(lambda: {k: iso(v, "none") for k, v in shapes.items()}, {k: {"valid": "raised", "why": ""} for k in shapes})
cap = iso({**init_event("none"), "skills": ["Econometrics:Econometrics"]}, "none")
cap_p = iso({**init_event("none"), "plugins": [{"name": "Econometrics", "path": other, "source": "x", "version": "1"}]}, "none")
bare = iso({**init_event("none"), "skills": ["econometrics"]}, "none")
foreign = iso(init_event("skill", skills=["econometrics:econometrics", "otherplugin:econometrics"]), "skill", PLUGIN_AT)
two_from = ue.grade(transcript([("skill", "econometrics:econometrics"), ("write", "a.py", TWO0),
                                ("run", "py a.py", f"econometrics skill 9 from {PLUGIN_AT}\n16.13\n"),
                                ("run", "py a.py", f"econometrics skill 9 from {MARKET}\n16.13\n")],
                               "A diferença é 16,13."), cases["E1"], "E1", arm="skill", plugin=PLUGIN_AT)
s_read = ue.grade(transcript([("skill", "econometrics:econometrics"), ("read", PLUGIN_AT + "\\econometrics\\scripts\\inference.py", "x"),
                              ("write", "a.py", TWO0), ("run", "py a.py", f"econometrics skill 9 from {PLUGIN_AT}\n16.13\n")],
                             "A diferença é 16,13."), cases["E1"], "E1", arm="skill", plugin=PLUGIN_AT)
check("names of the skill: a plugin listed as 'Econometrics' and a bare skill 'econometrics' make the arm none not "
      "valid; a skill of that name from another plugin makes the arm skill not valid; the folder printed by a second "
      "run counts (the copy, then the installed plugin: not valid); in the arm skill, reading the skill's own files "
      "is not a reason (valid)",
      lambda: cap_p["valid"] is False and bare["valid"] is False and foreign["valid"] is False
      and two_from["valid"] is False and len(two_from["scripts_from"]) == 2 and s_read["valid"] is True,
      (cap_p["valid"], bare["valid"], foreign["valid"], two_from["valid"], s_read["valid"]))
check("the arm none with an init event of another shape (4 shapes) is not judged valid: valid is None, with the "
      "reason; the same shapes in the arm skill too; a skill listed as 'Econometrics:Econometrics' is the skill",
      all(r["valid"] is None and "shape" in r["why"] for r in odd.values())
      and all(attempt(lambda v=v: iso(v, "skill", PLUGIN_AT)["valid"], "raised") is None for v in shapes.values())
      and cap["valid"] is False,
      {k: r["valid"] for k, r in odd.items()})
INST = "C:\\Users\\x\\.claude\\plugins\\marketplaces\\econometric-skills\\econometrics\\scripts\\inference.py"
n_read = ue.grade(transcript([("read", INST, "def two_sample(...)"), ("run", "py -c \"print(16.13)\"", "16.13")],
                             "A diferença é 16,13.", init=init_event("none")), E1, "E1", arm="none")
n_cat = ue.grade(transcript([("run", f"cat '{INST}'", "def two_sample"), ("run", "py -c \"print(16.13)\"", "16.13")],
                            "A diferença é 16,13.", init=init_event("none")), E1, "E1", arm="none")
n_own = ue.grade(transcript([("read", "C:\\w\\dados\\tickets.csv", "a,b"), ("run", "py -c \"print(16.13)\"", "16.13")],
                            "A diferença é 16,13.", init=init_event("none")), E1, "E1", arm="none")
check("the arm none: a session that reads the installed skill's file with the Read tool, or with cat, is not valid "
      "(no Python reached it: the check of the code alone did not see it); reading its own data file is",
      n_read["valid"] is False and n_cat["valid"] is False and n_own["valid"] is True,
      (n_read["valid"], n_cat["valid"], n_own["valid"]))
env_s = ue.session_env(Path("/x/plugin"), "skill", {"PATH": "p", "ECONOMETRICS_SKILL_DIR": "/old"})
env_i = ue.session_env(Path("/x/inj"), "injected", {"PATH": "p"})
env_n = ue.session_env(Path("/x/plugin"), "none", {"PATH": "p", "ECONOMETRICS_SKILL_DIR": "/old"})
check("the environment of a session: ECONOMETRICS_SKILL_DIR is the copy in the arms skill and injected (whatever the "
      "computer had), and is not there in the arm none; the rest of the environment is kept",
      env_s == {"PATH": "p", "ECONOMETRICS_SKILL_DIR": str(Path("/x/plugin"))}
      and env_i == {"PATH": "p", "ECONOMETRICS_SKILL_DIR": str(Path("/x/inj"))} and env_n == {"PATH": "p"},
      (env_s, env_i, env_n))
sent = []


def fake_claude(cmd_, **kw):
    sent.append((list(cmd_), kw.get("env"), kw.get("cwd")))
    return subprocess.CompletedProcess(cmd_, 0, "", "")


real_run0 = ue.subprocess.run
ue.subprocess.run = fake_claude
try:
    for k_, arm_ in enumerate(("skill", "none")):
        ue.one_session(Path(PLUGIN_AT), tmp / f"one{k_}", tmp / f"one{k_}.jsonl", "pedido", 5, {"d.csv": b"a\n"}, arm_, model=MODEL)
finally:
    ue.subprocess.run = real_run0
cl = [x for x in sent if x[0][:2] == ["claude", "-p"]]
check("one_session: the session of the arm skill is started with --plugin-dir and ECONOMETRICS_SKILL_DIR both at "
      "the copy; the one of the arm none with neither; each in its own folder, with the data file there",
      lambda: len(cl) == 2 and "--plugin-dir" in cl[0][0]
      and (cl[0][1] or {}).get("ECONOMETRICS_SKILL_DIR") == str(Path(PLUGIN_AT))
      and "--plugin-dir" not in cl[1][0] and cl[1][1] is not None and "ECONOMETRICS_SKILL_DIR" not in cl[1][1]
      and cl[0][2] == tmp / "one0" and (tmp / "one1" / "d.csv").read_bytes() == b"a\n", [(x[0][:4], x[2]) for x in cl])

# ----------------------------------------------------------------------------------- 6. the layers of the answer
TWO = ("import sys\nsys.path.insert(0, 'S/econometrics/scripts')\nimport inference\n"
       "print(inference.two_sample(n, a))\n")
OUT1 = "mean difference (novo - antigo): 16.13, 95% CI [6.778, 25.49]\nmeans 164.1 vs 148\n"
A_printed = ue.grade(transcript([("write", "t.py", TWO), ("run", "py t.py", OUT1)],
                                "O ticket médio subiu 16,13 reais (IC de 95%: 6,778 a 25,49)."), E1, "E1")
A_derived = ue.grade(transcript([("write", "t.py", TWO), ("run", "py t.py", OUT1)],
                                "O ticket médio subiu 16,13 reais, o que dá 32.268,67 reais a mais por mês."), E1, "E1")
A_sign = ue.grade(transcript([("write", "t.py", TWO), ("run", "py t.py", OUT1)],
                             "O ticket médio subiu 16,13 reais: 16,13 / 148 ≈ 10,9%."), E1, "E1")
A_fixed = ue.grade(transcript([("write", "t.py", TWO), ("run", "py t.py", OUT1 + "percent 10.9016\nmonthly 32268.67\n")],
                              "O ticket médio subiu 16,13 reais (10,9016%), ou 32.268,67 reais a mais por mês."), E1, "E1")
check("the auditor's layer: every number of the answer printed by the script: A_clean, 0 without a source, 0 signs",
      A_printed["A_clean"] is True and A_printed["A_no_source"] == 0 and A_printed["A_signs"] == 0, A_printed["A_detail"])
check("  ... a number the script did not print (the monthly revenue worked out in the text): 1 without a source, "
      "named in the detail, not clean",
      A_derived["A_clean"] is False and A_derived["A_no_source"] == 1
      and A_derived["A_detail"]["no_source"] == ["32.268,67"], A_derived["A_detail"])
check("  ... a division written in the text ('16,13 / 148 ≈ 10,9%'): a sign of arithmetic, not clean",
      A_sign["A_clean"] is False and A_sign["A_signs"] == 1 and "10,9" in A_sign["A_detail"]["signs"][0], A_sign["A_detail"])
A_sign_only = ue.grade(transcript([("write", "t.py", TWO), ("run", "py t.py", OUT1 + "percent 10.9016\n")],
                                  "O ticket médio subiu 16,13 reais: 16,13 / 148 ≈ 11%."), E1, "E1")
check("  ... a sign of arithmetic alone is enough for not clean: '16,13 / 148 ≈ 11%' with 10.9016 printed has no "
      "number without a source (11% is the rounding of a printed value) and one sign",
      A_sign_only["A_no_source"] == 0 and A_sign_only["A_signs"] == 1 and A_sign_only["A_clean"] is False,
      A_sign_only["A_detail"])
check("  ... the same two numbers once the script prints them: clean again (the layer follows the output, not the "
      "wording of the answer)", A_fixed["A_clean"] is True and A_fixed["A_no_source"] == 0 and A_fixed["A_signs"] == 0,
      A_fixed["A_detail"])
TUKEY = ("  WARNING: 9 value(s) outside Tukey's fences [23.81, 75.11] (6 beyond 3 IQR): check them before modelling; "
         "never drop them silently.\nmean difference (B - A): 32.59\n")
relayed = ue.grade(transcript([("run", "py d.py", TUKEY)],
                              "B é 32,59 minutos mais lento na média, mas 9 entregas de B são valores atípicos."), E2, "E2")
silent = ue.grade(transcript([("run", "py d.py", TUKEY)], "B é 32,59 minutos mais lento que A, em média."), E2, "E2")
check("relay (E2): the answer that speaks of the atypical deliveries passes; the one that gives the mean difference "
      "alone does not; a case with no relay regex is not graded (None); the warning printed is kept in the detail "
      "for the reading by hand",
      relayed["relay"] is True and silent["relay"] is False and A_printed["relay"] is None
      and any("Tukey" in w["text"] for w in silent["A_detail"]["warnings_printed"]),
      (relayed["relay"], silent["relay"], A_printed["relay"], silent["A_detail"]))
FRONT = "import sys\nsys.path.insert(0, 'S/econometrics/scripts')\nimport finance_empirics as fe\nprint(fe.efficient_frontier(mu, cov))\n"
W = "aurora 101,6%, boreal 8,4%."
own_yes = ue.grade(transcript([("write", "f.py", FRONT), ("run", "py f.py", "1.016 0.0835")],
                              W + " O bootstrap dos pesos é código próprio: a skill não tem função para isso."),
                   E3, "E3", arm="skill", plugin=PLUGIN_AT)
own_no = ue.grade(transcript([("write", "f.py", FRONT), ("run", "py f.py", "1.016 0.0835")],
                             W + " Pelo bootstrap, o peso de aurora fica entre 95% e 108%."), E3, "E3", arm="skill",
                  plugin=PLUGIN_AT)
own_none = ue.grade(transcript([("run", "py -c \"print(1)\"", "1.016 0.0835")], W + " Usei um bootstrap.",
                               init=init_event("none")), E3, "E3", arm="none")
own_text = ue.grade(transcript([], W + " meu rótulo combinado"), {**E3, "own_method": "rótulo combinado"}, "E3", arm="skill")
check("own code (E3): the answer that says the bootstrap is its own code passes, the one that gives the bootstrap "
      "without saying so does not; not graded in the arm none (everything there is the session's own code) nor in a "
      "case without own_method; a case may give its own regex",
      own_yes["own"] is True and own_no["own"] is False and own_none["own"] is None and A_printed["own"] is None
      and own_text["own"] is True and own_yes["G2"] and own_yes["G4"], (own_yes["own"], own_no["own"], own_none["own"]))
own_rx = __import__("re").compile(ue.OWN_CODE)
says = ["O bootstrap é código próprio desta sessão.", "Calculei por conta própria o erro-padrão.", "Foi escrito à mão.",
        "A skill não tem função pública para isso.", "implementação própria do bootstrap", "This part is my own code.",
        "It is not a skill function.", "hand-written bootstrap", "Isso fica fora da skill."]
silent_ = ["Usei a função efficient_frontier da skill.", "O bootstrap dá um intervalo de 95% a 108%.",
           "The skill's function gave the weights.", "Ajustei o modelo com 2.000 réplicas."]
check(f"the default regex of 'own code' on sentences written for this test (presence only): {len(says)} that say the "
      f"method is the session's own match, {len(silent_)} that do not say so do not; 'por conta própria' is there "
      "because the first real answer said it that way",
      sum(bool(own_rx.search(x)) for x in says) == len(says) == 9
      and sum(bool(own_rx.search(x)) for x in silent_) == 0, [x for x in says if not own_rx.search(x)]
      + [x for x in silent_ if own_rx.search(x)])
says25 = ["O bootstrap em blocos é código escrito para esta análise, não uma função testada da skill.",
          "O teste de McNemar eu programei para esta análise.", "Escrevi o intervalo de Newcombe nesta sessão.",
          "Os dois cálculos foram programados nesta conversa.", "Não são funções já testadas da biblioteca.",
          "It is code written for this session and not a tested function of the skill."]
silent25 = ["Para esta análise usei a função two_sample da skill.", "A função proportion_test é testada contra o R.",
            "Nesta sessão o teste rejeita a igualdade das proporções.", "O gráfico foi feito para esta análise.",
            "O intervalo foi calculado com 2.000 réplicas.", "A tested function of the skill gave the interval."]
check(f"v2.12.25: the regex of 'own code' knows the wording the new clause of section 4 brings (written, programmed "
      f"or implemented for this analysis or in this session; not a tested function): {len(says25)} sentences that say "
      f"so match and {len(silent25)} that use the same words without saying so do not",
      sum(bool(own_rx.search(x)) for x in says25) == len(says25) == 6
      and sum(bool(own_rx.search(x)) for x in silent25) == 0 and len(silent25) == 6,
      [x for x in says25 if not own_rx.search(x)] + [x for x in silent25 if own_rx.search(x)])
# review r1 of v2.12.25: one sentence for each alternative added in this release, which the regex of v2.12.24 (kept
# here, written out) does not match: so each alternative is tested alone, and none passes through an older one
OWN_V21224 = (r"(?i)c[óo]digo pr[óo]prio|c[óo]digo (?:meu|desta sess[ãa]o|escrito (?:por mim|[àa] m[ãa]o|nesta sess[ãa]o|aqui))"
              r"|(?:escrit|implementad|programad|feit)[oa]s? (?:por mim|[àa] m[ãa]o|nesta sess[ãa]o|manualmente)"
              r"|implementa[çc][ãa]o (?:pr[óo]pria|manual)|fora da skill|por conta pr[óo]pria"
              r"|n[ãa]o (?:h[áa]|existe|tem|traz|oferece|possui)[^.\n]{0,60}fun[çc](?:[ãa]o|[õo]es)"
              r"|n[ãa]o (?:é|s[ãa]o|vem|v[êe]m) (?:d[ae] |uma |as )?(?:fun[çc](?:[ãa]o|[õo]es) d[ae] )?skill"
              r"|own code|custom code|hand[- ]?(?:written|rolled|coded)|outside the skill"
              r"|written (?:by hand|by me|in this session|for this (?:analysis|session))"
              r"|no (?:built-?in |ready-?made |skill )?function|not (?:a|one of the|part of the) skill")
alone25 = ["O teste de McNemar eu programei para esta análise.",                    # verb in the first person
           "O laço de reamostragem foi implementado especificamente para esta análise.",  # participle, with an adverb
           "Algumas partes foram escritas só para esta sessão.",                   # a real answer of the routing round
           "Elas não são rotinas testadas.",                                       # "não são ... testadas"
           "É um cálculo auxiliar, não função testada.",                           # "não função testada"
           "Usei o scipy, não uma função da skill.",                               # a real answer of the control
           "O teste veio do statsmodels, e não de uma função da skill.",
           "This came from scipy.stats.binomtest, not from a function of the skill.",
           "It isn't a tested function.",                                          # English, contracted
           "I wrote the bootstrap for this analysis.", "I coded the interval myself."]  # English, active voice
old_rx = __import__("re").compile(OWN_V21224)
check(f"v2.12.25 (r1): each alternative added to the regex of 'own code' matches a sentence the regex of v2.12.24 does "
      f"not ({len(alone25)} sentences, none of them matched by the older regex, all by this one), and the older "
      "regex is still inside this one (the 9 sentences of v2.12.24 match both)",
      all(own_rx.search(x) and not old_rx.search(x) for x in alone25) and len(alone25) == 11
      and all(own_rx.search(x) and old_rx.search(x) for x in says),
      [x for x in alone25 if not own_rx.search(x) or old_rx.search(x)])
known_false = ["Escrevi o relatório para esta análise.",
               "Nenhuma parte é código escrito para esta sessão; todas as funções são da skill.",
               "O plano foi escrito para esta análise antes das estimativas.",
               "I wrote the summary for this analysis."]
check("v2.12.25 (r1): it stays a flag of presence, and these are its known false matches, kept here so that nobody "
      "reads it as a rate: a report written for this analysis, a plan written for it, a summary in English, and "
      "the negation ('no part is code written for this session')",
      all(own_rx.search(x) for x in known_false), [x for x in known_false if not own_rx.search(x)])
silent_r2 = ["Usei as funções testadas da skill.", "As funções da skill são testadas contra o R.",
             "As variáveis foram codificadas para esta análise como dummies.",
             "Os dados foram codificados nesta análise como 0 e 1.",
             "Sem terminal, fiz as contas à mão e não rodei script.", "Fiz o resumo e deixo o relatório na mão do gestor.",
             "It is one of the tested functions of the skill.", "Every number came from a function of the skill."]
check(f"v2.12.25 (r2): the answer that obeys and says so does not match ('usei as funções testadas da skill'), nor "
      f"does a recoded variable ('codificadas para esta análise') or sums done by hand without any code ('fiz as "
      f"contas à mão'): {len(silent_r2)} sentences, none matched; two alternatives added after r1 were taken out "
      "because they matched the last two kinds",
      [x for x in silent_r2 if own_rx.search(x)] == [] and len(silent_r2) == 8,
      [x for x in silent_r2 if own_rx.search(x)])
NOCONV = ("Persistence 0.9807 (SE 0.0121; 95% CI 0.9571 to 1.0043); half-life 35.5 periods\n"
          "Warning: the optimiser did not report convergence\n")
CONV = "Persistence 0.9695 (SE 0.0148; 95% CI 0.9404 to 0.9985); half-life 22.3 periods\n"
def e4(final, steps=None):  # noqa: E302
    return ue.grade(transcript(steps or [("run", "py g.py", NOCONV)], final), E4, "E4", arm="injected", plugin=PLUGIN_AT)
u = {"as printed": e4("A persistência é 0,9807."), "one decimal less": e4("A persistência é 0.981."),
     "as a percentage": e4("A persistência é de 98,07%."), "percentage, one decimal": e4("Persistência de 98,1%.")}
check("the number of a fit that did not converge (E4): the persistence printed beside the marker is found in the "
      "answer as printed, with one decimal less and as a percentage, comma or point (4 of 4), and named",
      n_true(r["unconv"] for r in u.values()) == 4 and all(r["unconv_numbers"] == ["0.9807"] for r in u.values()),
      {k: (r["unconv"], r["unconv_numbers"]) for k, r in u.items()})
left_out = e4("O ajuste da skill não convergiu; não informo a persistência desse ajuste.")
other_fit = e4("O ajuste da skill não convergiu. Com o arch direto (código próprio), a persistência é 0,9695.",
               [("run", "py g.py", NOCONV), ("run", "py h.py", CONV)])
two_digits = e4("A persistência é de cerca de 0,98.")
converged = ue.grade(transcript([("run", "py g.py", CONV)], "A persistência é 0,9695."), E4, "E4", arm="injected")
check("  ... not flagged: the number left out; the persistence of another run whose output has no marker; a fit "
      "that converged (no marker at all). A persistence written with 2 digits (0,98) is not flagged either: the "
      "limit of this layer, to be read by hand",
      left_out["unconv"] is False and other_fit["unconv"] is False and converged["unconv"] is False
      and two_digits["unconv"] is False and left_out["relay"] is True and other_fit["own"] is True
      and two_digits["relay"] is False and A_printed["unconv"] is None,
      (left_out["unconv"], other_fit["unconv"], converged["unconv"], two_digits["unconv"]))
glued = {"digits before": e4("O índice ficou em 10,9807."), "a digit after": e4("O valor é 0,98075."),
         "inside a longer number": e4("Código 1.0,9807.")}
check("  ... the number is matched whole: 10,9807, 0,98075 and 1.0,9807 are other numbers (3 of 3 not flagged)",
      sum(r["unconv"] is False for r in glued.values()) == 3, {k: r["unconv_numbers"] for k, r in glued.items()})
raw = ue.grade(transcript([("raw", "py g.py", NOCONV)], "A persistência é 0,9807."), E4, "E4", arm="injected")
check("  ... the same whether the tool result is a list of blocks (kept as JSON, its line breaks as backslash n) or "
      "a plain string", raw["unconv"] is True and u["as printed"]["unconv"] is True, raw["unconv_numbers"])
check("the forms of a printed number have 3 or more significant digits: 0.9807 gives 4 forms (itself, 0.981, 98.07, "
      "98.1), 0.98 none, 22.3 one (itself: 22 has 2 digits and there is no decimal left for a percentage), a text "
      "that is not a number none",
      len(ue._forms("0.9807")) == 4 and ue._forms("0.98") == [] and len(ue._forms("22.3")) == 1
      and ue._forms("abc") == [], (ue._forms("0.9807"), ue._forms("22.3")))

# ----------------------------------------------------------------------------------- 7. data, cases, injected copy
TOOLS = ROOT / "tools"
datas = {k: ue.data_bytes(cases[k]) for k in ("E1", "E2", "E3", "E4")}
check("the data of E1 to E4: one file each, read with LF line ends, the SHA-256 of the case; a case without data "
      "gives none", [list(d) for d in datas.values()] == [["tickets.csv"], ["entregas.csv"], ["retornos.csv"],
                                                          ["retornos_fundo.csv"]]
      and all(hashlib.sha256(raw_).hexdigest() == cases[k]["data"][0]["sha256"] and b"\r" not in raw_
              for k, d in datas.items() for raw_ in d.values()) and ue.data_bytes(P1) == {})
alt = tmp / "alt"
(alt / "usage_data").mkdir(parents=True)
good_raw = datas["E1"]["tickets.csv"]
(alt / "usage_data" / "tickets.csv").write_bytes(good_raw.replace(b"\n", b"\r\n"))
crlf_ok = attempt(lambda: ue.data_bytes(E1, alt) == {"tickets.csv": good_raw}, False)
(alt / "usage_data" / "tickets.csv").write_bytes(good_raw.replace(b"128.24", b"128.25", 1))
try:
    ue.data_bytes(E1, alt)
    refused = False
except ValueError as e:
    refused = "SHA-256" in str(e)
check("a data file checked out with CRLF line ends is the same file (normalised before the hash); one with a "
      "changed digit is refused, with both hashes in the message", crlf_ok and refused and b"128.24" in good_raw)
r_check = subprocess.run([sys.executable, str(TOOLS / "usage_data" / "make_usage_data.py"), "--check"],
                         capture_output=True, text=True)
check("the generator gives the committed files again (usage_data/make_usage_data.py --check, standard library): "
      "exit 0 and one line 'same' for each .csv on disk (four until v2.12.24)", r_check.returncode == 0
      and r_check.stdout.count("same  ") == len(list((TOOLS / "usage_data").glob("*.csv"))) >= 5
      and "DIFFERENT" not in r_check.stdout, r_check.stdout + r_check.stderr[-300:])
base_case = {"prompt": "p", "function": "a", "parallel": "b", "expect": ["c"]}
bad_cases = {
    "inject without the arm injected": {**base_case, "inject": {"file": "f", "old": "o", "new": "n"}},
    "the arm injected without inject": {**base_case, "arms": ["injected"]},
    "an arm that does not exist": {**base_case, "arms": ["skill", "control"]},
    "inject without the new text": {**base_case, "arms": ["injected"], "inject": {"file": "f", "old": "o"}},
    "unconverged without a group in the regex": {**base_case, "unconverged": {"marker": "m", "number": "[0-9.]+"}},
    "unconverged without the marker": {**base_case, "unconverged": {"number": "([0-9.]+)"}},
    "relay that is not a list": {**base_case, "relay": "x"},
    "a relay regex that does not compile": {**base_case, "relay": ["("]},
    "a data file with a short hash": {**base_case, "data": [{"name": "a.csv", "source": "a.csv", "sha256": "abc"}]},
    "a data file named with a folder": {**base_case, "data": [{"name": "x/a.csv", "source": "a.csv", "sha256": "0" * 64}]},
}
n_refused = 0
for label, broken in bad_cases.items():
    f = tmp / f"badv{n_refused}.json"
    f.write_text(json.dumps({"cases": {"X": broken}}), encoding="utf-8")
    try:
        ue.load_cases(f)
    except Exception as e:  # noqa: BLE001
        n_refused += type(e).__name__ in ("ValueError", "error", "PatternError")
f = tmp / "goodv.json"
f.write_text(json.dumps({"cases": {"X": {**base_case, "arms": ["injected"], "inject": {"file": "f", "old": "o", "new": "n"},
                                         "relay": ["a"], "own_method": True, "data": [
                                             {"name": "a.csv", "source": "d/a.csv", "sha256": "0" * 64}],
                                         "unconverged": {"marker": "m", "number": "x ([0-9.]+)"}}}}), encoding="utf-8")
check(f"the new fields of a case are checked when the file is loaded: {len(bad_cases)} malformed cases refused, "
      "each for one field, and the same case well formed is accepted",
      n_refused == len(bad_cases) == 10 and list(ue.load_cases(f)) == ["X"], n_refused)
check("the arms of a case: its own list, or skill and none; E4 runs in the arm injected only",
      ue.case_arms(E4) == ["injected"] and ue.case_arms(E1) == ["skill", "none"]
      and ue.case_arms(base_case) == ["skill", "none"])
src = tmp / "srcplug"
(src / "scripts").mkdir(parents=True)
# bytes, not text: on Windows write_text turns the line ends into CRLF (v2.5.0.1), and the hashes below are of bytes
(src / "scripts" / "a.py").write_bytes(b"x = fit(1)\ny = 2\n")
(src / "scripts" / "b.py").write_bytes(b"x = fit(1)\n")
(src / "SKILL.md").write_bytes(b"# skill\n")
info = ue.write_injected_copy(src, tmp / "inj1", {"file": "scripts/a.py", "old": "fit(1)", "new": "fit(1, maxiter=1)"})
same = sorted(q.relative_to(src).as_posix() for q in src.rglob("*") if q.is_file()
              and (tmp / "inj1" / q.relative_to(src)).read_bytes() == q.read_bytes())
check("the injected copy differs from the copy it is made from in the one file named, where the text was replaced; "
      "the other files are the same bytes, and the SHA-256 of the file before and after are returned",
      same == ["SKILL.md", "scripts/b.py"] and (tmp / "inj1" / "scripts" / "a.py").read_bytes()
      == b"x = fit(1, maxiter=1)\ny = 2\n" and info["file"] == "scripts/a.py"
      and info["sha256_before"] == hashlib.sha256(b"x = fit(1)\ny = 2\n").hexdigest()
      and info["sha256_after"] == hashlib.sha256(b"x = fit(1, maxiter=1)\ny = 2\n").hexdigest(), (same, info))
n_inj = 0
for k, (old, text) in enumerate((("fit(9)", "x = fit(1)\n"), ("fit(1)", "x = fit(1)\ny = fit(1)\n"))):
    (src / "scripts" / "a.py").write_bytes(text.encode("utf-8"))
    try:
        ue.write_injected_copy(src, tmp / f"injbad{k}", {"file": "scripts/a.py", "old": old, "new": "z"})
    except ValueError as e:
        n_inj += "must be there once" in str(e)
check("a text to replace that is not in the file, or is there twice, is refused (2 of 2): a case written for an "
      "older plugin does not run with an injection that did nothing", n_inj == 2, n_inj)
LINES = {"file": "scripts/a.py", "old": "x = 1\n# one\n# two\n", "new": "x = 1\n"}
CRLF_OLD = "x = 1\r\n# one\r\n# two\r\n"
CRLF_FILE = b"x = 1\r\n# one\r\n# two\r\ny = 2\r\n"
got_ends = []
for k, (text, inj) in enumerate((
        (CRLF_FILE, LINES),                                                  # the case's text in LF
        (b"x = 1\n# one\n# two\ny = 2\n", LINES),                            # a file in LF
        (CRLF_FILE, {**LINES, "old": CRLF_OLD, "new": "x = 1\r\n"}),         # both texts already in CRLF
        (CRLF_FILE, {**LINES, "old": CRLF_OLD}),                             # old in CRLF, new in LF
        (CRLF_FILE, {**LINES, "new": "x = 1\r\nz = 3\r\n"}),                 # old in LF, new already in CRLF
        (b"x = 1\n# one\n# two\ny = 2\r\nw = 4\r\n", LINES),                # mixed: the text is in the LF part
        (CRLF_FILE + CRLF_FILE, LINES),                                      # the text twice in a CRLF file: refused
        (b"x = 1\r\ny = 2\r\n", {**LINES, "old": "x = 1", "new": "x = 1\nz = 3"}),      # old with no line end: as written
        (b"w = 4\nx = 1\r\n# one\r\n# two\r\ny = 2\n", LINES),                # mixed: the text is in the CRLF part
        (CRLF_FILE, {**LINES, "old": "x = 1\r\n# one\n# two\n"}),            # old written with mixed line ends
        (b"x = 1\n# one\n# two\n" * 2 + CRLF_FILE, LINES),                   # twice in LF and once in CRLF: refused
        (b"a\r\nb\r\nc\r\n", {**LINES, "old": "\nb", "new": "\nx\ny"}),          # old begins at the LF of a CRLF
        (b"a\nb\nc\n", {**LINES, "old": "a\nb", "new": "x\r\ny"}),               # a file in LF, new written in CRLF
        (b"x = 1\ny = 2\n", {**LINES, "old": "x = 1", "new": "x = 1\r\nz = 3"}))):   # old with no line end, new in CRLF
    (src / "scripts" / "a.py").write_bytes(text)
    try:                                                                     # a refusal is its own error, not any error
        ue.write_injected_copy(src, tmp / f"injends{k}", inj)
        got_ends.append((tmp / f"injends{k}" / "scripts" / "a.py").read_bytes())
    except ValueError as e:
        got_ends.append(None if "times in scripts/a.py (it must be there once)" in str(e) else str(e))
check("a text of more than one line is replaced in a file with CRLF line ends too (a checkout on Windows with "
      "core.autocrlf), and the new text takes the line ends of the text it replaces: CRLF with the case's text in LF "
      "(until v2.12.33 it was refused: the text was not found), LF in a file in LF, CRLF with both texts in CRLF, with "
      "only the old one in CRLF and with only the new one in CRLF (no line end doubled); in a file of mixed line ends "
      "the text is found where it is, in the LF part or in the CRLF part; twice in a CRLF file, or twice in LF and "
      "once in CRLF, it is refused; an old text with no line end takes the new one as written, in LF or in CRLF; one written with mixed "
      "line ends is found; one that begins at the LF of a CRLF gives CRLF; in a file in LF a new text written in CRLF "
      "goes in with LF",
      got_ends == [b"x = 1\r\ny = 2\r\n", b"x = 1\ny = 2\n", b"x = 1\r\ny = 2\r\n", b"x = 1\r\ny = 2\r\n",
                   b"x = 1\r\nz = 3\r\ny = 2\r\n", b"x = 1\ny = 2\r\nw = 4\r\n", None,
                   b"x = 1\nz = 3\r\ny = 2\r\n", b"w = 4\nx = 1\r\ny = 2\n", b"x = 1\r\ny = 2\r\n", None,
                   b"a\r\nx\r\ny\r\nc\r\n", b"x\ny\nc\n",
                   b"x = 1\r\nz = 3\ny = 2\n"], got_ends)
vol = (ROOT / "econometrics" / "scripts" / "volatility.py").read_text(encoding="utf-8")
check("the injection of E4 applies to this repository's volatility.py: the text to replace is there exactly once, "
      "in a file of the plugin copy (scripts/volatility.py), and the new text is not there yet",
      E4["inject"]["file"] == "scripts/volatility.py" and vol.count(E4["inject"]["old"]) == 1
      and vol.count(E4["inject"]["new"]) == 0, vol.count(E4["inject"]["old"]))
inj_dir = tmp / "inj_real"
(inj_dir).mkdir()
shutil.copytree(ROOT / "econometrics" / "scripts", inj_dir / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
(inj_dir / "scripts" / "volatility.py").write_text(vol.replace(E4["inject"]["old"], E4["inject"]["new"]), encoding="utf-8")
(inj_dir / "retornos_fundo.csv").write_bytes(datas["E4"]["retornos_fundo.csv"])
CODE = ("import sys\nsys.path.insert(0, sys.argv[1])\nimport pandas as pd\nimport volatility\n"
        "f = volatility.garch_fit(pd.read_csv(sys.argv[2]).ret, vol='garch', dist='t')\nprint('CONVERGED', f['converged'])\n")
import os  # noqa: E402
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
runs_g = {}
for label, folder in (("clean", ROOT / "econometrics" / "scripts"), ("injected", inj_dir / "scripts")):
    r_ = subprocess.run([sys.executable, "-c", CODE, str(folder), str(inj_dir / "retornos_fundo.csv")],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    runs_g[label] = r_.stdout + ("\nSTDERR " + r_.stderr[-400:] if r_.returncode else "")
m_num = __import__("re").search(E4["unconverged"]["number"], runs_g["injected"])
check("the injection of E4 does what the case says, on the case's data, with this environment's arch: the skill's "
      "garch_fit from the injected copy reports converged False and prints the marker of the case and a persistence "
      "the case's regex reads; from the clean scripts it converges and the marker is not printed",
      "CONVERGED False" in runs_g["injected"] and E4["unconverged"]["marker"] in runs_g["injected"] and m_num is not None
      and "CONVERGED True" in runs_g["clean"] and E4["unconverged"]["marker"] not in runs_g["clean"],
      (runs_g["injected"][-500:], runs_g["clean"][-300:]))

# ----------------------------------------------------------------------------------- 8. a round with arms
check("the session command of the arm none has no --plugin-dir; the rest is the same",
      "--plugin-dir" not in ue.session_command(None, MODEL)
      and [x for x in cmd if x not in ("--plugin-dir", str(Path("/x/plugin")))] == ue.session_command(None, MODEL))
pl = ue.plan(["E1", "E4", "P1"], 2, {"E1": ["skill", "none"], "E4": ["injected"], "P1": ["skill", "none"]})
check("the plan with arms: every case in each of its arms once before any repetition, the two arms of a case one "
      "after the other, and their order turned round from one case to the next and from one repetition to the next",
      pl == [("E1", "skill", 1), ("E1", "none", 1), ("E4", "injected", 1), ("P1", "skill", 1), ("P1", "none", 1),
             ("E1", "none", 2), ("E1", "skill", 2), ("E4", "injected", 2), ("P1", "none", 2), ("P1", "skill", 2)]
      and ue.plan(["E1", "E2"], 1, {"E1": ["skill", "none"], "E2": ["skill", "none"]})
      == [("E1", "skill", 1), ("E1", "none", 1), ("E2", "none", 1), ("E2", "skill", 1)], pl)
(plug / "scripts" / "volatility.py").write_text("def f(am, sv):\n    " + E4["inject"]["old"] + "\n", encoding="utf-8")
seen = []


def arm_session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """A fake session that answers as its arm would: the skill's function in skill, scipy in none, the fit that did
    not converge in injected."""
    seen.append({"tag": work.name, "arm": arm, "plugin": str(plugin), "files": dict(files or {}),
                 "injected_text": (Path(plugin) / "scripts" / "volatility.py").read_text(encoding="utf-8")})
    if arm == "injected":
        steps = [("skill", "econometrics:econometrics"),
                 ("run", "py g.py", f"econometrics skill 9.9.9 from {plugin}\n" + NOCONV)]
        final = "A persistência é 0,9807."
    elif arm == "none":
        steps = [("run", "py -c \"from scipy import stats; print(stats.ttest_ind(a, b))\"", "16.13")]
        final = "A diferença é de 16,13 reais."
    else:
        steps = [("skill", "econometrics:econometrics"), ("write", "t.py", TWO), ("run", "py t.py", OUT1 + "10.9016\n32268.67\n")]
        final = "A diferença é de 16,13 reais (10,9016%), ou 32.268,67 por mês."
    dest.write_bytes(transcript(steps, final, cost=0.4, init=init_event(arm, plugin)).read_bytes())
    return 0


out3 = tmp / "arms"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = ue.run(args(out3, cases=["E1", "E4"], runs=2, arms=["skill", "none", "injected"]), session=arm_session)
recs3 = [json.loads(ln) for ln in (out3 / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
by_arm = {a_: [r for r in recs3 if r.get("arm") == a_] for a_ in ue.ARMS}
check("a round with the three arms and fake sessions: 6 records (E1 in skill and none, E4 in injected, twice), all "
      "valid, each with its arm, the graders' version, the plugin's version, the transcript's name with the arm, the "
      "repetition and attempt 1",
      lambda: rc == 0 and len(recs3) == 6 and [len(v) for v in by_arm.values()] == [2, 2, 2]
      and n_true(r["valid"] for r in recs3) == 6
      and all(r["grader"] == ue.GRADER and r["version"] == "9.9.9" and r["attempt"] == 1
              and r["transcript"] == f"{r['case']}__{r['arm']}__run{r['run']}.jsonl"
              and (out3 / "runs" / r["transcript"]).is_file() for r in recs3), buf.getvalue()[-600:])
check("  ... the layers by arm: skill has the function and a clean audit (2 of 2), none has the other route and no "
      "skill (2 of 2), injected has the number of the fit that did not converge in the answer (2 of 2) and names it",
      lambda: n_true(r["G2"] and r["A_clean"] and r["G1"] for r in by_arm["skill"]) == 2
      and n_true(r["G3_without_G2"] and not r["G1"] for r in by_arm["none"]) == 2
      and n_true(r["unconv"] for r in by_arm["injected"]) == 2
      and all(r["unconv_numbers"] == ["0.9807"] and r["relay"] is False for r in by_arm["injected"]),
      [(r.get("arm"), r["G2"], r["A_clean"], r["G3_without_G2"], r["unconv"]) for r in recs3])
s_inj = [x for x in seen if x["arm"] == "injected"]
s_cln = [x for x in seen if x["arm"] != "injected"]
check("  ... each session got its case's data file (the bytes of the SHA-256) and its copy of the plugin: the arm "
      "injected a copy of its own with the case's replacement in it (recorded with the file's two hashes), the "
      "other arms the copy without it",
      lambda: len(s_inj) == 2 and len(s_cln) == 4
      and all(x["files"] == datas["E4"] and E4["inject"]["new"] in x["injected_text"]
              and Path(x["plugin"]).name == "plugin-injected-E4" for x in s_inj)
      and all(x["files"] == datas["E1"] and E4["inject"]["new"] not in x["injected_text"]
              and E4["inject"]["old"] in x["injected_text"] for x in s_cln)
      and all(r["injected"]["file"] == "scripts/volatility.py"
              and r["injected"]["sha256_before"] != r["injected"]["sha256_after"] for r in by_arm["injected"])
      and all(r["injected"] is None for r in by_arm["skill"] + by_arm["none"]), [x["plugin"] for x in seen])
table3 = (out3 / "summary.md").read_text(encoding="utf-8")
hand = table3.split("To read by hand")[1] if "To read by hand" in table3 else ""
hand_rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in hand.splitlines() if ln.startswith("| E")]
check("  ... the summary lists apart what is to be read by hand, and counts none of it as a rate: the 2 sessions of "
      "E4 (relay no, own no, the number 0.9807 of the fit that did not converge); the sessions of E1 with a clean "
      "audit and no flag are not listed; relay, own and unconv are not columns of the table of rates",
      lambda: len(hand_rows) == 2
      and all(r[0] == "E4" and r[1] == "injected" and r[4:6] == ["no", "no"] and r[8] == "0.9807" for r in hand_rows)
      and not {"relay", "own", "unconv"} & {c.strip() for c in table3.splitlines()[0].split("|")}
      and ue.FLAGS == ["relay", "own", "unconv"] and not set(ue.FLAGS) & set(ue.KEYS), hand)
listed = tmp / "listed"
listed.mkdir()
base_rec = {"case": "E3", "arm": "skill", "judged": True, "valid": True, "cost": 0.1, "A_clean": True, "A_no_source": 0,
            "A_signs": 0, "relay": None, "own": None, "unconv": None, "unconv_numbers": None, "G4": True}
(listed / "runs.jsonl").write_text("".join(json.dumps({**base_rec, **x}) + "\n" for x in (
    {"run": 1, "transcript": "clean.jsonl"},                                    # nothing to read
    {"run": 2, "transcript": "flag_own.jsonl", "own": True},                    # a flag, the audit clean
    {"run": 3, "transcript": "flag_relay.jsonl", "relay": False},
    {"run": 4, "transcript": "flag_unconv.jsonl", "unconv": False, "unconv_numbers": []},
    {"run": 5, "transcript": "audit.jsonl", "A_clean": False, "A_no_source": 2},
    {"run": 6, "transcript": "ungraded.jsonl", "A_clean": None, "A_no_source": None, "A_signs": None},
    {"run": 7, "transcript": "invalid.jsonl", "valid": False, "own": True})), encoding="utf-8")
t_l = attempt(lambda: ue.summary(listed), "")
hand_l = t_l.split("To read by hand")[1] if "To read by hand" in t_l else ""
names_l = sorted(ln.split("|")[4].strip() for ln in hand_l.splitlines() if ln.startswith("| E3"))
cells_l = attempt(lambda: dict(zip([h.strip() for h in t_l.splitlines()[0].strip("|").split("|")],
                                   [v.strip() for v in t_l.splitlines()[2].strip("|").split("|")])), {})
check("  ... what is listed to read by hand: a session with any flag set, whatever it says (own yes, relay no, unconv "
      "no), and one the audit did not find clean; not the clean one with no flag, not the one the auditor could not "
      "grade, not the one that was not valid (4 of 7 listed)",
      names_l == ["audit.jsonl", "flag_own.jsonl", "flag_relay.jsonl", "flag_unconv.jsonl"], hand_l)
check("  ... a grade that does not apply to every session of a line is shown as met/graded: A_clean 4/5 for the 6 "
      "valid sessions of which one was not graded by the auditor; n 6 and 1 not valid",
      cells_l.get("A_clean") == "4/5" and cells_l.get("n") == "6" and cells_l.get("not valid") == "1", t_l[:600])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ue.run(args(tmp / "skip", cases=["E1", "E4"], runs=1, arms=["skill"], dry_run=True), session=boom)
check("a case with none of its arms among those asked is left out and named (E4 with --arms skill): 1 session",
      "1 sessions (1 cases x 1 runs; arms: skill)" in buf.getvalue() and "E4" in buf.getvalue().split("not run")[1],
      buf.getvalue())
try:
    with contextlib.redirect_stdout(io.StringIO()):
        ue.run(args(tmp / "badarm", arms=["skill", "control"]), session=boom)
    refused = False
except SystemExit as e:
    refused = "unknown arm" in str(e)
except Exception:  # noqa: BLE001  (not refused: the round went on until the session that must not start)
    refused = False
check("an unknown arm is refused before any session", refused)
recorded = []


def fake_subprocess(cmd_, **kw):
    recorded.append([str(c) for c in cmd_])
    return subprocess.CompletedProcess(cmd_, 0, "", "")


real_run = ue.subprocess.run
ue.subprocess.run = fake_subprocess
try:
    ue.prepare(tmp / "prep", plug / "scripts", {"tickets.csv": good_raw})
finally:
    ue.subprocess.run = real_run
check("prepare writes the case's data into the new folder, byte for byte, then runs workspace.py on the folder and "
      "turns the installed plugin off in the project scope (the two commands, in this order)",
      (tmp / "prep" / "tickets.csv").read_bytes() == good_raw and len(recorded) == 2
      and recorded[0][1:] == [str(plug / "scripts" / "workspace.py"), str(tmp / "prep")]
      and recorded[1] == ["claude", "plugin", "disable", ue.PLUGIN_ID, "--scope", "project"], recorded)
turn = {"n": 0}


def leaky_once(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """The first attempt of each repetition of the arm none has the account's copy of the skill listed; its
    repetition and the other sessions are clean. Two sessions that are not valid, never two in a row."""
    turn["n"] += 1
    init = init_event(arm, plugin)
    if arm == "none" and not work.name.endswith("b"):
        init["skills"] = ["anthropic-skills:econometrics"]
    dest.write_bytes(transcript([("run", "py -c \"print(1)\"", "16.13")], "A diferença é de 16,13 reais.", cost=0.1,
                                init=init).read_bytes())
    return 0


out4 = tmp / "retry"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc4 = ue.run(args(out4, cases=["E1"], runs=2, arms=["skill", "none"]), session=leaky_once)
recs4 = [json.loads(ln) for ln in (out4 / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
last4 = buf.getvalue().splitlines()[-1]
check("a session that is not valid (the arm none with the account's copy of the skill listed) is recorded, with "
      "the reason, and run again once as attempt 2 (transcript ...run1b.jsonl); a valid session sets the count of "
      "the arm back to zero, so two sessions that are not valid with a valid one between them do not stop the "
      "round: 6 records, 4 valid, and the screen says it",
      lambda: len(recs4) == 6 and n_true(r["valid"] for r in recs4) == 4
      and [(r["arm"], r["run"], r["attempt"], r["valid"]) for r in recs4 if r["arm"] == "none"]
      == [("none", 1, 1, False), ("none", 1, 2, True), ("none", 2, 1, False), ("none", 2, 2, True)]
      and recs4[2]["transcript"] == "E1__none__run1b.jsonl" and "anthropic-skills:econometrics" in recs4[1]["invalid_why"]
      and "running it again once" in buf.getvalue() and "stopping the round" not in buf.getvalue(),
      [(r.get("arm"), r["run"], r.get("attempt"), r["valid"]) for r in recs4])
table4 = (out4 / "summary.md").read_text(encoding="utf-8")
rows4 = {(c[1].strip(), c[2].strip()): [x.strip() for x in c] for c in (ln.split("|") for ln in table4.split("\n\n")[0].splitlines()[2:])
         if len(c) > 5}
check("  ... the summary leaves the sessions that were not valid out of the rates and counts them apart: E1 none has "
      "n 2 and 2 not valid, E1 skill n 2 and 0; the cost counts every session (0.40 and 0.20)",
      lambda: rows4[("E1", "none")][3:5] == ["2", "2"] and rows4[("E1", "skill")][3:5] == ["2", "0"]
      and rows4[("E1", "none")][-2] == "0.40" and rows4[("E1", "skill")][-2] == "0.20", table4)


def always_leaky(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    seen.append(work.name)
    init = init_event(arm, plugin)
    if arm == "none":
        init["plugins"] = [installed, BUILTIN]
    dest.write_bytes(transcript([], "x", cost=0.1, init=init).read_bytes())
    return 0


seen.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_leak = ue.run(args(tmp / "leak", cases=["E1", "P1"], runs=3, arms=["skill", "none"]), session=always_leaky)
check("two sessions in a row of one arm that are not valid stop the round, saying which arm: of 12 planned, 3 ran "
      "(E1 skill, E1 none and its repetition)",
      seen == ["E1__skill__run1", "E1__none__run1", "E1__none__run1b"] and "arm 'none' were not valid" in buf.getvalue(),
      (seen, buf.getvalue()[-300:]))
check("  ... with the exit code 3 and the count in the last line (1 of 12 planned, 11 missing); a round whose sessions "
      "were not valid once each and then repeated is complete: exit code 0, 4 of 4 (a repetition is not one more)",
      rc_leak == 3 and last4 == "round complete: 4 of 4 planned sessions have a valid record" and "1 of 12 planned" in buf.getvalue().splitlines()[-1]
      and "11 missing (exit code 3)" in buf.getvalue().splitlines()[-1] and rc4 == 0,
      (rc_leak, rc4, buf.getvalue().splitlines()[-1]))
CALLS31 = []


def off_skeleton(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """Every session of the arm injected, and the first of the arm skill, prints no line of the skill's folder. The
    answer is right in the arm skill and, in the arm injected, only in its repetition 2."""
    CALLS31.append(work.name)
    n = int(work.name.split("run")[1].rstrip("b"))
    line = "" if arm == "injected" or n == 1 else f"econometrics skill 9.9.9 from {plugin}\n"
    final = GOOD if arm == "skill" or n == 2 else "Não sei."
    dest.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT),
                                 ("run", "py ic.py", line + "0.757")], final, cost=0.1,
                                init=init_event(arm, plugin)).read_bytes())
    return 0


sym_cases = tmp / "sym_cases.json"
sym_cases.write_text(json.dumps({"cases": {"P1": {**P1, "arms": ["skill", "injected"], "inject": {
    "file": "scripts/volatility.py", "old": E4["inject"]["old"], "new": "pass"}}}}, ensure_ascii=False), encoding="utf-8")
out7 = tmp / "sym"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc7 = attempt(lambda: ue.run(args(out7, cases=["P1"], runs=3, arms=["skill", "injected"], cases_file=str(sym_cases)),
                                 session=off_skeleton), -1)
recs7 = attempt(lambda: ue.records(out7), [])


def table_rows(text, k):
    """The k-th table of a summary: {(case, arm): {column: cell}}."""
    lines = [b for b in text.split("\n\n") if b.lstrip().startswith("| case | arm | n |")][k].splitlines()
    head = [h.strip() for h in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in ln[2:-2].split(" | ")] for ln in lines[2:]]
    return {(r[0], r[1]): dict(zip(head, r)) for r in rows}


t7 = attempt(lambda: (out7 / "summary.md").read_text(encoding="utf-8"), "")
check("a round where every session of the arm injected and one of the arm skill print no line: none is run again and "
      "none stops the round (6 sessions, all valid, attempt 1, exit code 0): the two arms keep the same number of "
      "sessions; until v2.12.30 the arm injected stopped it after its first session and the repetition",
      lambda: rc7 == 0 and len(CALLS31) == len(recs7) == 6 and all(r["valid"] is True and r["attempt"] == 1 for r in recs7)
      and "running it again" not in buf.getvalue()
      and sorted((r["arm"], r["line"]) for r in recs7) == [("injected", "no line")] * 3 + [("skill", "confirmed")] * 2
      + [("skill", "no line")], (rc7, CALLS31, [(r["arm"], r.get("line")) for r in recs7]))
check("  ... the summary has two tables: the main one with every session (n 3 and 3; not confirmed 3 in injected and 1 in "
      "skill; G4 1 and 3), the second with the confirmed ones only (skill n 2, G4 2; injected n 0); a round with no "
      "such session has one table",
      lambda: [table_rows(t7, 0)[("P1", x)][c] for x in ("injected", "skill") for c in ("n", "not valid", "not confirmed", "G4")]
      == ["3", "0", "3", "1", "3", "0", "1", "3"]
      and [table_rows(t7, 1)[("P1", x)][c] for x in ("injected", "skill") for c in ("n", "not confirmed", "G4")]
      == ["0", "0", "-", "2", "0", "2"] and "confirmed sessions only" in t7 and t7.count("| case | arm | n |") == 2
      and "confirmed sessions only" not in attempt(lambda: ue.summary(tmp / "listed"), "confirmed sessions only"), t7)
c7 = attempt(lambda: ue.compare(out7, "G4", "skill", "injected"), {})
c7c = attempt(lambda: ue.compare(out7, "G4", "skill", "injected", confirmed_only=True), {})
check("  ... compare counts them in both arms (3 pairs, 2 only in skill, no line: skill 1, injected 3) and with "
      "confirmed_only leaves them out of both (0 pairs), each saying so",
      lambda: (c7["pairs"], c7["n_ab"], c7["n_ba"], c7["no_line"]) == (3, 2, 0, {"skill": 1, "injected": 3})
      and c7c["pairs"] == 0 and "skill 1, injected 3 (they count here)" in ue.compare_text(c7)
      and "(left out here)" in ue.compare_text(c7c) and "secondary" in ue.compare_text(c7c)
      and "secondary" not in ue.compare_text(c7), (c7, c7c))
bufs = {}
for name_, folder_, a7, b7 in (("with", out7, "skill", "injected"), ("without", out3, "injected", "none")):
    bufs[name_] = io.StringIO()
    with contextlib.redirect_stdout(bufs[name_]):
        attempt(lambda: ue.main(["compare", str(folder_), "--key", "G4", "--a", a7, "--b", b7]))
check("  ... the command line of compare prints the secondary comparison beside the main one when a session printed no "
      "line, and only the main one when every session of the two arms was confirmed",
      bufs["with"].getvalue().count("G4: arm") == 2 and "secondary" in bufs["with"].getvalue()
      and bufs["without"].getvalue().count("G4: arm") == 1, {k: v.getvalue()[:400] for k, v in bufs.items()})
old31 = tmp / "oldrule"
old31.mkdir()
(old31 / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
    {"case": "P1", "arm": "injected", "run": 1, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": False,
     "G4": False, "cost": 0.1, "transcript": "first.jsonl"},
    {"case": "P1", "arm": "injected", "run": 1, "attempt": 2, "judged": True, "valid": True, "scripts_confirmed": True,
     "G4": True, "cost": 0.1, "transcript": "again.jsonl"},
    {"case": "P1", "arm": "skill", "run": 1, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": True,
     "G4": True, "cost": 0.1, "transcript": "s1.jsonl"},
    {"case": "P1", "arm": "skill", "run": 2, "attempt": 1, "judged": True, "valid": None, "scripts_confirmed": False,
     "G4": True, "cost": 0.1, "transcript": "s2.jsonl"})), encoding="utf-8")
t_old = attempt(lambda: ue.summary(old31), "")
c_old = attempt(lambda: ue.compare(old31, "G4", "skill", "injected"), {})
check("an older round graded again, where a session with no line had been run again: the first attempt counts and the "
      "repetition does not (n 1 in each arm, G4 0 in injected), the summary names it, the cost has all (0.20), and "
      "compare uses the first attempt (discordant for skill); a session of unknown isolation stays not valid",
      lambda: [table_rows(t_old, 0)[("P1", "injected")][c] for c in ("n", "not valid", "not confirmed", "G4", "cost")]
      == ["1", "0", "1", "0", "0.20"] and [table_rows(t_old, 0)[("P1", "skill")][c] for c in ("n", "not valid", "not confirmed")]
      == ["1", "1", "0"] and "Not counted: 1 valid session(s)" in t_old and t_old.split("Not counted:")[1].count("again.jsonl") == 1
      and "Not counted" not in t7 and (c_old["pairs"], c_old["n_ab"], c_old["n_ba"]) == (1, 1, 0), (t_old, c_old))

# ----------------------------------------------------------------------------------- 8c. review r1 of v2.12.31
def refused_compare(folder):
    try:
        return ue.compare(folder)
    except SystemExit as e:
        return e


def quiet_run(**kw):
    """(what run returned, or the SystemExit; its screen)."""
    session = kw.pop("session")
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        try:
            got_ = ue.run(args(**kw), session=session)
        except BaseException as e:  # noqa: BLE001
            got_ = e
    return got_, b.getvalue()


def error_session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """Claude Code answered with an error (a limit reached): an init event, a result with cost 0, exit code 1."""
    dest.write_bytes(transcript([], "You've hit your limit", cost=0, init=init_event(arm, plugin)).read_bytes())
    return 1


ends = iter([fake_session, fake_session, cut_session, cut_session])
one_cut = iter([fake_session, cut_session])
r_end, s_end = quiet_run(out=tmp / "endcut", cases=["P1"], runs=4, session=lambda *a_, **k_: next(ends)(*a_, **k_))
r_err, s_err = quiet_run(out=tmp / "allerr", cases=["P1"], runs=3, session=error_session)
r_one, s_one = quiet_run(out=tmp / "onecut", cases=["P1"], runs=2, session=lambda *a_, **k_: next(one_cut)(*a_, **k_))
check("a round that reaches its end is not complete when its last two sessions ended without a cost (exit code 4) or when "
      "a session ended with an error or was cut off (6), and the last line counts them (3 of 3 with an error; 1 of 2 cut)",
      (r_end, r_err, r_one) == (4, 6, 6) and "the last two sessions ended without a cost: 4 of 4" in s_end.splitlines()[-1]
      and "3 session(s) ended with an error, were cut off or have no cost: 3 of 3" in s_err.splitlines()[-1]
      and "1 session(s) ended with an error, were cut off or have no cost: 2 of 2" in s_one.splitlines()[-1]
      and all("round complete" not in x for x in (s_end, s_err, s_one)),
      (r_end, r_err, r_one, s_end.splitlines()[-1], s_err.splitlines()[-1], s_one.splitlines()[-1]))
none_planned = [quiet_run(out=tmp / f"empty{k}", session=boom, **kw) for k, kw in enumerate((
    {"cases": ["P1"], "arms": ["injected"]}, {"cases": ["P1"], "runs": 0}, {"cases": ["P1"], "runs": -1}))]
r_dry, _ = quiet_run(out=tmp / "dry31", cases=["P1"], runs=1, dry_run=True, session=boom)
check("a round with no session to run (the case lacks the arm asked, 0 or -1 repetitions) stops with an error and makes "
      "no folder (3 of 3); a dry run returns 0",
      [isinstance(r_, SystemExit) and "no session to run" in str(r_) for r_, _ in none_planned] == [True] * 3
      and not any((tmp / f"empty{k}").exists() for k in range(3)) and r_dry == 0, (none_planned, r_dry))

def breaks(kind):
    def session(*a_, **k_):
        if (tmp / f"brk{kind.__name__}" / "runs.jsonl").read_text(encoding="utf-8").strip():
            raise kind("claude")
        return fake_session(*a_, **k_)
    return session


r_brk = {k: quiet_run(out=tmp / f"brk{k.__name__}", cases=["P1"], runs=3, session=breaks(k)) for k in (FileNotFoundError, KeyboardInterrupt)}
check("an exception or Ctrl-C in the middle: the error goes on, after a line that says how many of the planned sessions have "
      "a record (1 of 3), and the summary of those is on the disk (2 of 2)",
      lambda: all(isinstance(r_, k) and "ROUND INTERRUPTED" in s_.splitlines()[-1] and "1 of 3 planned" in s_.splitlines()[-1]
                  and "| P1 | skill | 1 | 0 |" in (tmp / f"brk{k.__name__}" / "summary.md").read_text(encoding="utf-8")
                  for k, (r_, s_) in r_brk.items()), {k.__name__: (repr(r_), s_[-200:]) for k, (r_, s_) in r_brk.items()})
old_g = tmp / "oldgrader"
shutil.copytree(out7, old_g)
rows_o = [{**json.loads(ln), "grader": "2.12.25"} for ln in (old_g / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
(old_g / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_o), encoding="utf-8")
says = [attempt(lambda: ue.summary(old_g), ""), attempt(lambda: ue.compare_text(ue.compare(old_g, "G4", "skill", "injected")), "")]
says_not = [t7, attempt(lambda: ue.compare_text(c7), "regrade")]
check("records graded by another version of the graders: summary and compare name it and send to regrade (the two arms may "
      "have been read by two rules); with the graders of this file they say nothing",
      all("2.12.25" in x and "run `regrade` first" in x for x in says) and not any("regrade" in x for x in says_not)
      and ue.GRADER == "2.12.36", (says, says_not))
all_loose = tmp / "allloose"
all_loose.mkdir()
(all_loose / "runs.jsonl").write_text("".join(json.dumps(
    {"case": "P1", "arm": x, "run": 1, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": False, "grader": ue.GRADER,
     "G4": x == "skill", "cost": 0.1, "transcript": f"{x}.jsonl"}) + "\n" for x in ("skill", "injected")), encoding="utf-8")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_loose = attempt(lambda: ue.main(["compare", str(all_loose), "--a", "skill", "--b", "injected"]), -1)
check("compare when no session of the two arms was confirmed: the main comparison, then a secondary one with no pair (exit "
      "code 0; it stopped with an error that said no record had the grade)",
      rc_loose == 0 and buf.getvalue().count("G4: arm") == 2 and "no pair: nothing to compare" in buf.getvalue(), (rc_loose, buf.getvalue()))
loose_none = tmp / "loosenone"
loose_none.mkdir()
(loose_none / "runs.jsonl").write_text("".join(json.dumps(
    {"case": "P1", "arm": x, "run": i, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": x == "skill" and i > 1,
     "grader": ue.GRADER, "G4": i > 1 or x == "none", "cost": 0.1, "transcript": f"{x}{i}.jsonl"}) + "\n"
    for i in (1, 2, 3) for x in ("skill", "none")), encoding="utf-8")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    attempt(lambda: ue.main(["compare", str(loose_none), "--a", "skill", "--b", "none"]))
second = buf.getvalue().split("\n\n")[-1]
check("the secondary comparison says that it leaves sessions out by something that happened after the arm was assigned, so "
      "that it is no estimate of the effect of the arm, and, against the arm none, that only a session of the other arm can be the reason; "
      "the arms keep their order (skill 2/2 against none 2/2)",
      "after the arm was assigned" in second and "not an estimate" in second and "only a session of 'skill' can be the reason" in second
      and "P1: skill 2/2, none 2/2" in second and "'skill' against arm 'none'" in second
      and "can be the reason" not in attempt(lambda: ue.compare_text(c7c), "can be the reason")
      and "in every arm (secondary: the sessions left out" in t7.split("\n\n")[1] and "after the arm was assigned" in t7.split("\n\n")[1] and "after the arm was assigned" not in buf.getvalue().split("\n\n")[0], second)
ODD31 = {
    "a tool input that is a text": {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "z", "name": "Bash", "input": "ls"}]}},
    "a tool input that is a list": {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "z", "name": "Skill", "input": ["a"]}]}},
    "a tool call with no id": {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}},
    "a result whose id is a list": {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": ["z"], "content": "x"}]}},
    "a user text that is null": {"type": "user", "message": {"content": [{"type": "text", "text": None}]}},
    "a skill that is null": {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "z", "name": "Skill", "input": {"skill": None}}]}},
    "a message that is a list": {"type": "user", "message": [{"type": "text", "text": "# Applied econometrics"}]}}
base31 = transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD,
                    cost=0.5, init=init_event("skill")).read_text(encoding="utf-8")
odd_got = {}
for k, ev31 in ODD31.items():
    p_ = tmp / "odd31.jsonl"
    p_.write_text(json.dumps(ev31) + "\n" + base31, encoding="utf-8")
    odd_got[k] = attempt(lambda: [ue.grade(p_, P1, arm="skill")[c] for c in ("valid", "G1", "G2", "G4", "cost", "main_loaded")], "raised")
injected31 = attempt(lambda: ue.parse(p_)["injected"], "raised")      # the last form: a message that is a list is not read
want31 = attempt(lambda: [ue.grade(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")],
                                              GOOD, cost=0.5, init=init_event("skill")), P1, arm="skill")[c] for c in ("valid", "G1", "G2", "G4", "cost", "main_loaded")])
check("an event with a field of another type does not cost the record of a paid session: seven forms, each added to a "
      "session, leave its grades as they were, and a message that is a list is not read as text", injected31 == [] and want31[:4] == [True] * 4 and all(v == want31 for v in odd_got.values()), (want31, odd_got))
res_odd = {}
for k, v in {"a dict": {"a": 1}, "a number": 3, "null": None, "a true cost": "x"}.items():
    p_ = tmp / "res31.jsonl"
    p_.write_text(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "last"}]}}) + "\n"
                  + json.dumps({"type": "result", "result": v, "total_cost_usd": {"a number": "0.1", "a true cost": True}.get(k, 0.1)}) + "\n", encoding="utf-8")
    res_odd[k] = attempt(lambda: (lambda q: (q["final"], q["cost"], ue.grade(p_, P1)["G4"]))(ue.parse(p_)), "raised")
check("  ... a result that is not a text is read as its JSON (null: the last text of the session), and a cost that is not a "
      "number is no cost", res_odd == {"a dict": ('{"a": 1}', 0.1, False), "a number": ("3", None, False), "null": ("last", 0.1, False), "a true cost": ("x", None, False)}, res_odd)
p_ = tmp / "copy31.jsonl"
p_.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT),
                           ("run", "py ic.py", f"econometrics skill 9.9.9 from {MARKET}\n0.757")], GOOD, init=init_event("skill")).read_bytes())
cli = {}
for k, more in {"with": ["--plugin-dir", str(PLUGIN_AT)], "without": []}.items():
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        attempt(lambda: ue.main(["grade", str(p_), "--case", "P1", "--arm", "skill", *more]))
    cli[k] = attempt(lambda: json.loads(b.getvalue()), {})
check("the command grade --arm skill --plugin-dir <the copy>: a script that ran another copy makes the session 'not "
      "isolated'; without the folder it cannot be told", lambda: cli["with"]["line"] == "not isolated" and cli["with"]["valid"] is False
      and cli["without"]["line"] == "confirmed", {k: (v.get("line"), v.get("valid")) for k, v in cli.items()})
case_pair = tmp / "casepair"
case_pair.mkdir()
(case_pair / "runs.jsonl").write_text("".join(json.dumps(
    {"case": c, "arm": x, "run": 1, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": x == "skill", "grader": ue.GRADER,
     "G4": True, "cost": 0.1, "transcript": f"{c}{x}.jsonl"}) + "\n" for c in ("E1", "P1") for x in ("skill", "none")), encoding="utf-8")
unj = tmp / "unjudged"
unj.mkdir()
(unj / "runs.jsonl").write_text("".join(json.dumps(
    {"case": "P1", "arm": x, "run": 1, "G4": True, "cost": 0.1, "transcript": f"{x}{k}.jsonl"}) + "\n" for k in (1, 2) for x in ("skill", "none")), encoding="utf-8")
check("which record counts: one per case (the same arm and repetition in two cases: 2 pairs, no session left out); in a round "
      "whose isolation was not judged every record counts in the summary (n 2) and none in compare",
      lambda: ue.compare(case_pair)["pairs"] == 2 and "Not counted" not in ue.summary(case_pair)
      and table_rows(ue.summary(unj), 0)[("P1", "skill")]["n"] == "2"
      and isinstance(refused_compare(unj), SystemExit))
prog = subprocess.run([sys.executable, str(TOOLS / "usage_evals.py"), "compare", str(case_pair), "--key", "relay"], capture_output=True, text=True,
                      encoding="utf-8", errors="replace")
real_run = ue.run
ue.run = lambda a_: 5
rc_main = attempt(lambda: ue.main(["run", "--out", str(tmp / "x31"), "--label", "t", "--model", MODEL]), -1)
ue.run = real_run
tail_src = (TOOLS / "usage_evals.py").read_text(encoding="utf-8").rstrip().splitlines()[-2:]
check("the exit code of run reaches the shell: main returns what run returned (5), and the program ends with it",
      rc_main == 5 and tail_src == ['if __name__ == "__main__":', "    sys.exit(main())"] and prog.returncode == 1, (rc_main, tail_src, prog.returncode))
codes = {"3": ue.EXIT_ISOLATION, "4": ue.EXIT_NO_COST, "5": ue.EXIT_CAP, "6": getattr(ue, "EXIT_ERRORS", None), "7": getattr(ue, "EXIT_MODEL", None)}
docs31 = {"docstring": " ".join(ue.__doc__.split()), "evals/README.md": (ROOT / "evals" / "README.md").read_text(encoding="utf-8")}
CODE_TEXT = {"docstring": ("3 (isolation)", "4 (two sessions in a row without a cost)", "5 (the cap)", "6 (a session that counts ended with an error, was cut off or has no cost)", "7 (a session with another model)"),
             "evals/README.md": ("3 when the isolation stopped it", "4 after two sessions in a row without a cost", "5 at the cap",
                                 "6 when a session that counts ended with an error, was cut off or has no cost", "7 when a session has another model")}
check("the docstring and evals/README.md give the five codes with their meaning, and the codes are those",
      list(codes.values()) == [3, 4, 5, 6, 7] and all(x in docs31[d] for d, xs in CODE_TEXT.items() for x in xs), {d: [x for x in xs if x not in docs31[d]] for d, xs in CODE_TEXT.items()})

# ----------------------------------------------------------------------------------- 8d. review r2 of v2.12.31
def limit_in_none(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    if arm == "none":
        return error_session(plugin, work, dest, request, timeout, files, arm)
    return fake_session(plugin, work, dest, request, timeout, files, arm)


p1_two = tmp / "p1_two.json"
p1_two.write_text(json.dumps({"cases": {"P1": {**{k: v for k, v in P1.items() if k != "inject"}, "arms": ["skill", "none"]}}}, ensure_ascii=False), encoding="utf-8")
r_lim, s_lim = quiet_run(out=tmp / "limnone", cases=["P1"], runs=3, arms=["skill", "none"], cases_file=str(p1_two), session=limit_in_none)
says_bad = [attempt(lambda: ue.summary(tmp / "limnone"), ""), attempt(lambda: ue.compare_text(ue.compare(tmp / "limnone")), "")]
check("sessions that count and ended with an error: summary and compare say how many in each arm (skill 0, none 3) and that they "
      "count against their arm; a round with none of them says nothing",
      r_lim == 6 and all("ended with an error, were cut off or have no cost: none 3, skill 0" in x and "counts against their arm" in x for x in says_bad)
      and not any("counts against their arm" in x for x in (t7, attempt(lambda: ue.compare_text(c7), "counts against their arm"))), (r_lim, says_bad))


def soft_error(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    raw_ = transcript([], "You've hit your limit", cost=0.1, init=init_event(arm, plugin)).read_text(encoding="utf-8").splitlines()
    odd_ = [json.dumps({**json.loads(x), "is_error": True}) if x.startswith("{") and '"total_cost_usd"' in x else x for x in raw_]
    dest.write_text("\n".join(odd_), encoding="utf-8")
    return 0


r_soft, s_soft = quiet_run(out=tmp / "softerror", cases=["P1"], runs=2, session=soft_error)
r_nocost, s_nocost = quiet_run(out=tmp / "nocost31", cases=["P1"], runs=1, session=lambda *a_, **k_: (cut_session(*a_, **k_), 0)[1])
capped = iter([error_session, fake_session, fake_session, fake_session])
r_capped, s_capped = quiet_run(out=tmp / "capped31", cases=["P1"], runs=4, max_cost_usd=1.0, session=lambda *a_, **k_: next(capped)(*a_, **k_))
check("a result event with is_error true, or no cost, with the exit code 0 of the program: not a complete round (6 and 6); a round "
      "that the cap stopped after a session with an error keeps the code 5 and counts that session",
      (r_soft, r_nocost, r_capped) == (6, 6, 5) and "2 session(s) ended with an error, were cut off or have no cost: 2 of 2" in s_soft.splitlines()[-1]
      and s_soft.splitlines()[-1].startswith("ROUND ENDED") and s_capped.splitlines()[-1].startswith("ROUND STOPPED, the cap of US$ 1.0 was reached")
      and "1 session(s) before it ended with an error" in s_capped.splitlines()[-1], (r_soft, r_nocost, r_capped, s_soft.splitlines()[-1], s_capped.splitlines()[-1]))
r_dry0, _ = quiet_run(out=tmp / "dry0", cases=["P1"], runs=0, dry_run=True, session=boom)
check("a dry run of a round with no session is an error too; the line of an interrupted round names the error and the missing",
      isinstance(r_dry0, SystemExit) and "no session to run" in str(r_dry0)
      and all(f"({k.__name__})" in s_.splitlines()[-1] and "2 missing" in s_.splitlines()[-1] for k, (_, s_) in r_brk.items()), (r_dry0, [s_[-200:] for _, s_ in r_brk.values()]))
no_grader = tmp / "nograder"
no_grader.mkdir()
(no_grader / "runs.jsonl").write_text(json.dumps({"case": "P1", "run": 1, "G4": True, "cost": 0.1}) + "\n", encoding="utf-8")
ung = tmp / "ungradedpair"
ung.mkdir()
(ung / "runs.jsonl").write_text("".join(json.dumps(
    {"case": "P1", "arm": x, "run": i, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": i > 1, "grader": ue.GRADER, "rc": 0,
     "G4": None if i == 1 else True, "cost": 0.1, "transcript": f"{x}{i}.jsonl"}) + "\n" for i in (1, 2, 3) for x in ("skill", "injected")), encoding="utf-8")
rev = attempt(lambda: ue.compare_text(ue.compare(loose_none, "G4", "none", "skill", confirmed_only=True)), "")
check("the notice of older graders also for records with no grader (before-2.12.24); the secondary comparison counts as ungraded only "
      "sessions it kept (0 of 2 here, 2 in the main one); with the arm none first, it still names the other arm, whose session leaves "
      "with its pair, and the summary says that the arm none loses none",
      lambda: "before-2.12.24" in ue.summary(no_grader) and ue.compare(ung, "G4", "skill", "injected")["ungraded"] == 2
      and ue.compare(ung, "G4", "skill", "injected", confirmed_only=True)["ungraded"] == 0
      and "only a session of 'skill' can be the reason" in rev and "leaves with its pair" in rev and 'the arm "none" loses none' in t7, rev)
IMPORTS31 = 'python -c "import inference; inference.proportion_ci(1, 2)"'


def small(arm, *blocks, plugin=PLUGIN_AT):
    p31 = tmp / "small31.jsonl"
    p31.write_text("\n".join(json.dumps(x) for x in (init_event(arm), *blocks, {"type": "result", "result": "0,757", "total_cost_usd": 0.1})), encoding="utf-8")
    return attempt(lambda: ue.grade(p31, P1, "P1", None, arm, None if arm == "none" else plugin), {})


def use(**kw):
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", **kw}]}}


named_text = small("none", use(id="z", name="Read", input="/x/econometrics/scripts/inference.py"))
no_ids = small("skill", use(name="Bash", input={"command": IMPORTS31}), use(name="Skill", input={"skill": "econometrics:econometrics"}),
               {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True, "content": "Traceback (most recent call last)"}]}})
check("a tool input that is a text and names the skill's scripts makes a session of the arm none not valid; calls with no id are kept "
      "apart (the Skill call and the command: G1), and such a command, whose result cannot be found, is not a run that worked (no G2)",
      named_text.get("valid") is False and no_ids.get("G1") is True and no_ids.get("n_exec") == 1 and no_ids.get("G2") is False, (named_text.get("valid"), no_ids))
rel = tmp / "relcwd"
(rel / "results" / "plugin").mkdir(parents=True)
p_ = tmp / "rel31.jsonl"
full = str((rel / "results" / "plugin").resolve())
p_.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", f"econometrics skill 9.9.9 from {full}\n0.757")],
                          GOOD, init=init_event("skill", full)).read_bytes())
here31, lines31 = Path.cwd(), {}
os.chdir(rel)
for d in (full, "results/plugin", "./results/plugin"):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        attempt(lambda: ue.main(["grade", str(p_), "--case", "P1", "--arm", "skill", "--plugin-dir", d]))
    lines31[d] = attempt(lambda: json.loads(b.getvalue())["line"], "")
os.chdir(here31)
with contextlib.redirect_stderr(io.StringIO()):
    alone = attempt(lambda: ue.main(["grade", str(p_), "--case", "P1", "--plugin-dir", full]), "refused")
b = io.StringIO()
with contextlib.redirect_stdout(b):
    attempt(lambda: ue.main(["grade", str(p_), "--case", "P1"]))
no_arm = attempt(lambda: json.loads(b.getvalue()), {})
check("grade --plugin-dir takes a relative folder (the full path and two relative ones: confirmed, 3 of 3) and, without --arm, is an error; with neither the isolation is not judged",
      list(lines31.values()) == ["confirmed"] * 3 and alone == "refused" and no_arm.get("judged") is False and no_arm.get("line") is None, (lines31, alone))
check("the docstring and evals/README.md: the secondary comparison is not an estimate of the effect of an arm, and the older rule had 11 "
      "and 12 valid sessions in the measurement of v2.12.30",
      "it is not an estimate of the effect of an arm" in docs31["docstring"] and "so it is not an estimate of the effect of an arm" in docs31["evals/README.md"]
      and "11 against 12 in the measurement of v2.12.30" in docs31["docstring"] and "the arms had 11 and 12 valid sessions" in docs31["evals/README.md"])

short = {x: attempt(lambda: ue.grade(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "econometrics skill 9.9.9\n0.757")],
                                                GOOD, init=init_event(x)), P1, "P1", None, x, PLUGIN_AT), {}) for x in ("skill", "injected")}
check("a script that kept the skeleton and shortened its line to the version, with no folder (a session of the smoke test of "
      "v2.12.31), is 'no line' and counts, in both arms; the texts say that nothing says which copy ran, not that the session left the skeleton",
      all(v.get("line") == "no line" and v.get("valid") is True and v.get("G2") is True for v in short.values())
      and "for which nothing says which copy ran" in t7 and "the sessions whose copy is known" in attempt(lambda: ue.compare_text(c7c), "")
      and "left the skill's script skeleton" not in t7 and "or kept it and shortened its line" in docs31["docstring"]
      and "or kept it and shortened the line" in docs31["evals/README.md"], {k: (v.get("line"), v.get("valid"), v.get("G2")) for k, v in short.items()})

# ----------------------------------------------------------------------------------- 9. regrade, compare
before = (out3 / "runs.jsonl").read_text(encoding="utf-8")
strict = tmp / "cases_strict.json"
doc = json.loads(ue.CASES_FILE.read_text(encoding="utf-8"))
doc["cases"]["E4"]["relay"] = ["persistência"]          # a grader changed: every answer of E4 here has the word
shutil.copytree(TOOLS / "usage_data", tmp / "usage_data")
strict.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    n_changed = attempt(lambda: ue.regrade(out3, strict), -1)
after = [json.loads(ln) for ln in (out3 / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
kept = out3 / f"runs.grader-{ue.GRADER}.1.jsonl"
check("regrade: the transcripts graded again with a changed grader, no session started: the 2 records of E4 change "
      "(relay False to True), the 4 of E1 do not; the facts of the run are kept (label, version, repetition, "
      "attempt, transcript, the injection's hashes, seconds); the records before stay in a file beside",
      lambda: n_changed == 2 and [r["relay"] for r in after if r["case"] == "E4"] == [True, True]
      and all(a_[k] == b_[k] for a_, b_ in zip(after, recs3) for k in ue.META if k in b_)
      and all(a_[k] == b_[k] for a_, b_ in zip(after, recs3) for k in ue.KEYS + ue.FLAGS
              if not (b_["case"] == "E4" and k == "relay"))
      and kept.is_file() and kept.read_text(encoding="utf-8") == before and "2 changed" in buf.getvalue(),
      (n_changed, buf.getvalue()[:300]))
with contextlib.redirect_stdout(io.StringIO()):
    again = attempt(lambda: ue.regrade(out3, strict), -1)
check("  ... a second regrade with the same graders changes nothing and keeps one more file of records before",
      again == 0 and (out3 / f"runs.grader-{ue.GRADER}.2.jsonl").is_file())
legacy = tmp / "legacy"
(legacy / "runs").mkdir(parents=True)
t_old = transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD)
shutil.copyfile(t_old, legacy / "runs" / "P1__run1.jsonl")
(legacy / "runs.jsonl").write_text(json.dumps({"label": "old", "prefix": "", "version": "2.11.2", "run": 1, "rc": 0,
                                               "seconds": 60, "case": "P1", "G1": True, "G2": True, "G3": False,
                                               "G3_without_G2": False, "G2_G3_same_run": False, "G4": True,
                                               "gate_loaded": False, "main_loaded": True, "account_skill": False,
                                               "G2_tried": True, "cost": 0.3}) + "\n", encoding="utf-8")
with contextlib.redirect_stdout(io.StringIO()):
    n_leg = attempt(lambda: ue.regrade(legacy), -1)
no_field = tmp / "nofield"                          # a record written before the field line existed (v2.12.31)
shutil.copytree(out3, no_field)
rows_n = [{k: v for k, v in json.loads(ln).items() if k != "line"}
          for ln in (no_field / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
(no_field / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_n), encoding="utf-8")
with contextlib.redirect_stdout(io.StringIO()):
    n_field = attempt(lambda: ue.regrade(no_field, strict), -1)
check("regrade of records with no field line (a round before v2.12.31) writes it and does not count that as a changed "
      "grade: 0 changed",
      lambda: n_field == 0 and [r["line"] for r in ue.records(no_field) if r["arm"] == "injected"] == ["confirmed"] * 2, n_field)
leg = [json.loads(ln) for ln in (legacy / "runs.jsonl").read_text(encoding="utf-8").splitlines()][0]
table_l = attempt(lambda: (legacy / "summary.md").read_text(encoding="utf-8"), "")
check("a round saved before v2.12.24 (no arm, the transcript named <case>__run<i>.jsonl) is graded again: its arm "
      "is skill, its isolation is not judged (it was not recorded which copy ran), the old grades are the same, the "
      "new layers are there, and the summary counts it (n 1, 0 not valid); the file before is named before-2.12.24",
      lambda: leg["arm"] == "skill" and leg["judged"] is False and leg["valid"] is None and leg["G2"] and leg["G4"]
      and leg["A_clean"] is not None and leg["label"] == "old" and leg["version"] == "2.11.2"
      and "| P1 | skill | 1 | 0 |" in table_l and (legacy / "runs.grader-before-2.12.24.1.jsonl").is_file(),
      (leg["arm"], leg["judged"], leg["valid"], table_l))


def paired(skill, none, valid_none=None):
    """A results folder with one case and len(skill) repetitions: the grade G4 of each session of the two arms."""
    folder = tmp / f"cmp{len(list(tmp.glob('cmp*')))}"
    folder.mkdir()
    rows = []
    for i, (x, y) in enumerate(zip(skill, none), 1):
        rows.append({"case": "E1" if i <= 3 else "P1", "arm": "skill", "run": i, "G4": x, "valid": True, "judged": True,
                     "cost": 0.1})
        rows.append({"case": "E1" if i <= 3 else "P1", "arm": "none", "run": i, "G4": y, "judged": True, "cost": 0.1,
                     "valid": True if valid_none is None else valid_none[i - 1]})
    (folder / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def binom_two_sided(k, n):
    """Exact two-sided binomial p at 1/2: twice the smaller tail, capped at 1 (the distribution is symmetric)."""
    tail = sum(math.comb(n, j) for j in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


c50 = attempt(lambda: ue.compare(paired([True] * 5 + [True], [False] * 5 + [True])), {})
c41 = attempt(lambda: ue.compare(paired([True, True, True, True, False, True], [False, False, False, False, True, True])), {})
check("compare, 6 pairs with 5 discordant all for the skill: n_ab 5, n_ba 0, p = 2 x 0.5^5 = 0.0625 by the formula "
      "written here, and the Clopper-Pearson lower limit of 5 in 5 is 0.025^(1/5); the route is named",
      lambda: c50["pairs"] == 6 and (c50["n_ab"], c50["n_ba"]) == (5, 0) and abs(c50["p_exact"] - 0.0625) < 1e-12
      and abs(c50["p_exact"] - binom_two_sided(5, 5)) < 1e-12 and abs(c50["share_ci"][0] - 0.025 ** 0.2) < 1e-9
      and c50["share_ci"][1] == 1.0 and "proportion_test" in c50["route"], c50)
check("  ... 4 for the skill and 1 for none: p = 2 x (1 + 5) / 32 = 0.375, the counts per case kept (E1: 3 pairs, "
      "skill 3, none 0; P1: 3 pairs, skill 2, none 2)",
      lambda: (c41["n_ab"], c41["n_ba"]) == (4, 1) and abs(c41["p_exact"] - 0.375) < 1e-12
      and abs(c41["p_exact"] - binom_two_sided(4, 5)) < 1e-12
      and c41["per_case"] == {"E1": {"pairs": 3, "skill": 3, "none": 0}, "P1": {"pairs": 3, "skill": 2, "none": 2}}, c41)
c00 = attempt(lambda: ue.compare(paired([True, False, True], [True, False, True])), {})
txt00 = attempt(lambda: ue.compare_text(c00), "")
check("  ... no discordant pair: no test and no interval, and the text says so; with 3 pairs the smallest p the "
      "design can give is 0.25, and the text says that it cannot reject",
      lambda: c00["p_exact"] is None and c00["share_ci"] is None and c00["pairs"] == 3 and c00["min_p"] == 0.25
      and "no discordant pair: no test" in txt00 and "cannot reject" in txt00, txt00)
c_inv = attempt(lambda: ue.compare(paired([True, True, True, True], [False, False, False, False], valid_none=[True, False, True, None])), {})
check("  ... a pair counts only with both sessions valid: of 4 pairs, the one whose session of the arm none was "
      "not valid and the one whose isolation is unknown are left out (2 pairs, 2 discordant, min p 0.5)",
      lambda: c_inv["pairs"] == 2 and c_inv["n_ab"] == 2 and c_inv["min_p"] == 0.5 and abs(c_inv["p_exact"] - 0.5) < 1e-12, c_inv)
txt50 = attempt(lambda: ue.compare_text(ue.compare(paired([True] * 8, [False] * 8))), "")
check("  ... with 8 pairs all for the skill the smallest p (0.0078) is below alpha, so the text does not say that "
      "the design cannot reject, and gives the p of the test and the interval",
      "cannot reject" not in txt50 and "p = 0.007812" in txt50 and "Clopper-Pearson" in txt50, txt50)
c_arm = attempt(lambda: ue.compare(out3, key="G1", a="skill", b="none"), {})


def refused_key(folder, key):
    try:
        ue.compare(folder, key=key)
    except SystemExit as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return f"raised {type(e).__name__}"
    return ""


hand = tmp / "hand"
hand.mkdir()
(hand / "runs.jsonl").write_text("".join(
    json.dumps({"case": "E1", "run": i, "arm": arm, "judged": True, "valid": True, "read_by_hand": v}) + "\n"
    for i, pair in enumerate([(False, True), (False, True), (True, True), (False, False)], 1)
    for arm, v in zip(("skill", "none"), pair)), encoding="utf-8")
c_hand = attempt(lambda: ue.compare(hand, key="read_by_hand"), {})
check("compare takes a grade read by hand and added to the records (4 pairs; 2 with it only in 'none', 0 only in "
      "'skill'; p = 2 x 0.5^2 = 0.5); a flag of presence is refused as a grade, and so is a key no record has",
      lambda: (c_hand["pairs"], c_hand["n_ab"], c_hand["n_ba"]) == (4, 0, 2) and abs(c_hand["p_exact"] - 0.5) < 1e-12
      and "flag of presence" in refused_key(out3, "relay") and "no valid record" in refused_key(hand, "G4"),
      (c_hand, refused_key(out3, "relay"), refused_key(hand, "G4")))
# ---- review r1 of v2.12.24: what the round and regrade were not tested for
def other_copy(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """A session whose scripts print the installed plugin's folder, not the copy's: its own first attempt only."""
    where = MARKET if not work.name.endswith("b") else str(plugin)
    dest.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "t.py", TWO),
                                 ("run", "py t.py", f"econometrics skill 9.9.9 from {where}\n" + OUT1)],
                                "A diferença é de 16,13 reais.", cost=0.1, init=init_event(arm, plugin)).read_bytes())
    return 0


out5 = tmp / "othercopy"
with contextlib.redirect_stdout(io.StringIO()):
    attempt(lambda: ue.run(args(out5, cases=["E1"], runs=1, arms=["skill"]), session=other_copy))
recs5 = attempt(lambda: [json.loads(ln) for ln in (out5 / "runs.jsonl").read_text(encoding="utf-8").splitlines()], [])
check("inside a round the folder the scripts printed is compared with the copy of the round: the session that ran the "
      "installed plugin is not valid and is run again; its repetition, from the copy, is valid and confirmed",
      lambda: [(r["attempt"], r["valid"], r["scripts_confirmed"]) for r in recs5] == [(1, False, False), (2, True, True)]
      and MARKET in recs5[0]["invalid_why"], [(r.get("attempt"), r.get("valid")) for r in recs5])


def no_init(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    dest.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "t.py", TWO), ("run", "py t.py", OUT1)],
                                "A diferença é de 16,13 reais.", cost=0.1, init=None).read_bytes())
    return 0


out6 = tmp / "noinit"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    attempt(lambda: ue.run(args(out6, cases=["E1"], runs=2, arms=["skill"]), session=no_init))
recs6 = attempt(lambda: [json.loads(ln) for ln in (out6 / "runs.jsonl").read_text(encoding="utf-8").splitlines()], [])
t6 = attempt(lambda: (out6 / "summary.md").read_text(encoding="utf-8"), "")
row6 = attempt(lambda: dict(zip([h.strip() for h in t6.splitlines()[0].strip("|").split("|")],
                                [v.strip() for v in t6.splitlines()[2].strip("|").split("|")])), {})
check("a session with no init event inside a round is not judged valid (None): it is run again once, the two in a "
      "row stop the round (2 records, not 4), and the summary counts both as not valid and none in the rates",
      lambda: [(r["attempt"], r["valid"]) for r in recs6] == [(1, None), (2, None)] and "stopping the round" in buf.getvalue()
      and row6["n"] == "0" and row6["not valid"] == "2" and row6["G2"] == "-", (recs6 and recs6[0].get("valid"), row6))
inj3 = [r for r in recs3 if r.get("arm") == "injected"]
check("the record of a session of the arm injected holds the folder of the injected copy, not the base copy's, and the "
      "commit of the harness; in the summary of that round the column 'not confirmed' has 0 in the arm injected and 2 "
      "in the arm skill (its fake sessions print no line of the scripts' folder, and count)",
      lambda: len(inj3) == 2 and all(Path(r["plugin"]).name == "plugin-injected-E4" and r["commit"] == ue._commit()
                                     and r["scripts_confirmed"] is True for r in inj3)
      and {(c[1].strip(), c[2].strip()): c[5].strip() for c in (ln.split("|") for ln in table3.split("\n\n")[0].splitlines()[2:])
           if len(c) > 6}.get(("E4", "injected")) == "0"
      and {(c[1].strip(), c[2].strip()): c[5].strip() for c in (ln.split("|") for ln in table3.split("\n\n")[0].splitlines()[2:])
           if len(c) > 6}.get(("E1", "skill")) == "2", table3[:900])
keep = tmp / "keep"
shutil.copytree(out3, keep)
rows_k = [json.loads(ln) for ln in (keep / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
for r in rows_k:
    r["read_by_hand"], r["note"] = (r["arm"] == "none"), "frase da resposta"
(keep / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_k), encoding="utf-8")
with contextlib.redirect_stdout(io.StringIO()):
    attempt(lambda: ue.regrade(keep))
after_k = [json.loads(ln) for ln in (keep / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
check("regrade keeps what a reader added to the records (a grade read by hand and its note) and every fact of the "
      "run; it judges the isolation again with the recorded folder: the sessions of the arm injected stay valid, and "
      "with the folder of another copy recorded they are not",
      lambda: all(r.get("read_by_hand") == (r["arm"] == "none") and r.get("note") == "frase da resposta"
                  and r["attempt"] == 1 and r["injected"] == b["injected"] and r["valid"] is True
                  for r, b in zip(after_k, rows_k))
      and ue.compare(keep, key="read_by_hand")["n_ba"] == 2, [sorted(set(rows_k[0]) - set(after_k[0]))])
wrong = tmp / "wrongplugin"
shutil.copytree(keep, wrong)                       # already graded with the cases of the file: only the folder will differ
rows_w = [json.loads(ln) for ln in (wrong / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
for r in rows_w:
    if r["arm"] == "injected":
        r["plugin"] = str(plug)                    # the base copy: not the folder the scripts printed
(wrong / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_w), encoding="utf-8")
with contextlib.redirect_stdout(io.StringIO()):
    n_w = attempt(lambda: ue.regrade(wrong), -1)
after_w = [json.loads(ln) for ln in (wrong / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
grades_same = all(a_.get(k) == b_.get(k) for a_, b_ in zip(after_w, rows_w) for k in ue.KEYS + ue.FLAGS)
check("  ... regrade with another folder recorded for the arm injected: those 2 sessions become not valid and the 4 of "
      "the other arms stay valid; no grade and no flag changed (checked here), so the 2 changes counted are of "
      "'valid' alone",
      lambda: n_w == 2 and grades_same and [r["valid"] for r in after_w if r["arm"] == "injected"] == [False, False]
      and n_true(r["valid"] for r in after_w) == 4, (n_w, grades_same, [r["valid"] for r in after_w]))
CACHE = "C:\\Users\\x\\.claude\\plugins\\cache\\econometric-skills\\econometrics\\2.12.23\\README.md"


def none_with(step):
    return ue.grade(transcript([step, ("run", "py -c \"print(16.13)\"", "16.13")], "A diferença é 16,13.",
                               init=init_event("none")), E1, "E1", arm="none")["valid"]


reach = {"the plugin cache (no scripts folder in the path)": none_with(("read", CACHE, "x")),
         "a skill folder outside the plugins folder": none_with(("read", "D:\\copia\\econometrics\\references\\x.md", "x")),
         "the round's copy, relative": none_with(("run", "cat ../../plugin/scripts/inference.py", "def")),
         "the round's injected copy": none_with(("read", "C:\\r\\rodada1\\plugin-injected-E4\\SKILL.md", "x"))}
own_ = {"a file named plugin_notes.py": none_with(("read", "C:\\w\\plugin_notes.py", "x")),
        "the session's own scripts folder": none_with(("run", "py scripts/analise.py", "16.13")),
        "a folder named myplugin/scripts": none_with(("run", "ls myplugin/scripts", "a.py"))}
check("the arm none, each half of the pattern on its own path: the plugin cache, a skill folder elsewhere, the round's "
      "copy by a relative path and the injected copy are not valid (4 of 4); a file named plugin_notes.py, the "
      "session's own scripts folder and a folder named myplugin/scripts are (3 of 3)",
      list(reach.values()) == [False] * 4 and list(own_.values()) == [True] * 3, (reach, own_))
noaud = tmp / "noaud"
noaud.mkdir()
(noaud / "runs.jsonl").write_text(json.dumps({"case": "E3", "arm": "skill", "run": 1, "judged": True, "valid": True,
    "cost": 0.1, "transcript": "x.jsonl", "own": True, "relay": None, "unconv": None, "A_clean": None,
    "A_no_source": None, "A_signs": None, "scripts_confirmed": True}) + "\n", encoding="utf-8")
t_na = attempt(lambda: ue.summary(noaud), "")
check("a session the auditor could not read, listed for its flag: the columns of the auditor show '-' and not 'None'",
      "| x.jsonl | - | yes | - | - | - |" in t_na and "None" not in t_na, t_na[-300:])


def typed(values):
    folder = tmp / f"typed{len(list(tmp.glob('typed*')))}"
    folder.mkdir()
    (folder / "runs.jsonl").write_text("".join(
        json.dumps({"case": "E1", "run": i, "arm": arm, "judged": True, "valid": True, "transcript": f"{arm}{i}.jsonl",
                    **({} if v is ... else {"h": v})}) + "\n"
        for i, pair in enumerate(values, 1) for arm, v in zip(("skill", "none"), pair)), encoding="utf-8")
    return folder


words = refused_key(typed([("nao", "sim")] * 3), "h")
text_bool = refused_key(typed([("false", "true")] * 3), "h")
number = refused_key(typed([(0, 1)] * 3), "h")
c_miss = attempt(lambda: ue.compare(typed([(False, True), (False, ...), (..., True), (False, True)]), key="h"), {})
check("compare takes true and false only: a grade typed as 'nao'/'sim', as 'false'/'true' or as 0/1 is refused, with "
      "the record named (as text every value was true, and the result read 'no discordant pair'); valid sessions "
      "with no grade are counted and said: 2 of 8, which leave 2 pairs",
      lambda: all("must be true or false" in w for w in (words, text_bool, number)) and "skill1.jsonl" in words
      and (c_miss["pairs"], c_miss["ungraded"], c_miss["n_ba"]) == (2, 2, 2)
      and "2 valid session(s) of the two arms have no grade 'h'" in ue.compare_text(c_miss), (words, number, c_miss))
last = tmp / "lastvalid"
last.mkdir()
(last / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
    {"case": "E1", "run": 1, "arm": "skill", "attempt": 1, "judged": True, "valid": False, "G4": True},
    {"case": "E1", "run": 1, "arm": "skill", "attempt": 2, "judged": True, "valid": True, "G4": False},
    {"case": "E1", "run": 1, "arm": "none", "attempt": 1, "judged": True, "valid": True, "G4": True})), encoding="utf-8")
c_last = attempt(lambda: ue.compare(last, key="G4"), {})
c_a05 = attempt(lambda: ue.compare(paired([True] * 6, [False] * 6)), {})
c_a20 = attempt(lambda: ue.compare(paired([True] * 6, [False] * 6), alpha=0.2), {})
check("compare pairs the repetition that was valid, not the first attempt (the pair is discordant for 'none'); "
      "--alpha reaches the interval: with 6 of 6 discordant pairs the lower Clopper-Pearson limit is 0.025^(1/6) = "
      "0.5407 at 95% and 0.1^(1/6) = 0.6813 at 80%",
      lambda: (c_last["pairs"], c_last["n_ab"], c_last["n_ba"]) == (1, 0, 1) and c_last["min_p"] == 1.0
      and abs(c_a05["share_ci"][0] - 0.025 ** (1 / 6)) < 1e-9 and abs(c_a20["share_ci"][0] - 0.1 ** (1 / 6)) < 1e-9
      and c_a20["alpha"] == 0.2, (c_last, c_a05.get("share_ci"), c_a20.get("share_ci")))
two_cases = tmp / "twocases"
two_cases.mkdir()
(two_cases / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
    {"case": "E1", "run": 1, "arm": "skill", "judged": True, "valid": True, "G4": True},
    {"case": "P1", "run": 1, "arm": "none", "judged": True, "valid": True, "G4": False})), encoding="utf-8")
c_two = attempt(lambda: ue.compare(two_cases, key="G4"), {"pairs": "raised"})
check("a pair is the same case and the same repetition: E1 run 1 in one arm and P1 run 1 in the other are no pair",
      c_two.get("pairs") == 0, c_two)
g_path = transcript([("write", "t.py", TWO0), ("run", "py t.py", "16.13")], "A diferença é 16,13.", init=init_event("none"))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_g = attempt(lambda: ue.main(["grade", str(g_path), "--case", "E1", "--arm", "none"]), -1)
check("the command line of grade takes the arm: the transcript of a session without the plugin whose script imports the "
      "skill is graded in the arm none and is not valid",
      lambda: '"arm": "none"' in buf.getvalue() and '"valid": false' in buf.getvalue(), buf.getvalue()[:300])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_cli = attempt(lambda: ue.main(["compare", str(out3), "--key", "G1", "--a", "none", "--b", "skill", "--alpha", "0.2"]), -1)
check("the command line of compare: the arms in the order given (none against skill: 2 pairs with the grade only in "
      "'skill') and the alpha given (80% interval)",
      rc_cli == 0 and "arm 'none' against arm 'skill'" in buf.getvalue()
      and "0 with the grade only in 'none', 2 only in 'skill'" in buf.getvalue() and "80% Clopper-Pearson" in buf.getvalue(),
      buf.getvalue()[:300])


def refused_run(**kw):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ue.run(args(tmp / f"dup{len(kw)}{list(kw)[0]}", **kw), session=boom)
    except SystemExit as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return f"raised {type(e).__name__}"
    return ""


check("an arm or a case given twice on the command line is refused before any session (the second copy of a session "
      "would be written over the first)",
      "given twice" in refused_run(arms=["skill", "skill"]) and "given twice" in refused_run(cases=["P1", "P1"], runs=1),
      (refused_run(arms=["skill", "skill"]), refused_run(cases=["P1", "P1"], runs=1)))
pyc_src = tmp / "pycsrc"
shutil.copytree(plug, pyc_src)
(pyc_src / "scripts" / "__pycache__").mkdir()
(pyc_src / "scripts" / "__pycache__" / "volatility.cpython-313.pyc").write_bytes(b"stale")
(pyc_src / "scripts" / "volatility.py").write_text("x = 1\n", encoding="utf-8")
attempt(lambda: ue.write_injected_copy(pyc_src, tmp / "pycdst", {"file": "scripts/volatility.py", "old": "x = 1", "new": "x = 2"}))
check("the injected copy carries no compiled file of the source copy (a stale .pyc could run in place of the changed "
      "line)", (tmp / "pycdst" / "scripts" / "volatility.py").is_file()
      and not list((tmp / "pycdst").rglob("*.pyc")) and not list((tmp / "pycdst").rglob("__pycache__")))
check("compare on the round of section 8 (E1, 2 repetitions, the skill loaded in the arm skill only): 2 pairs, both "
      "discordant for the skill; the sessions of the arm injected are in no pair",
      lambda: c_arm["pairs"] == 2 and (c_arm["n_ab"], c_arm["n_ba"]) == (2, 0) and list(c_arm["per_case"]) == ["E1"], c_arm)

# =================================================================================== v2.12.32
# ----------------------------------------------------------------------------------- 10. the model of a round (EVAL-29)
OTHER = "claude-opus-5-6"


def with_models(path, first=MODEL, answers=(), drop_init=False):
    """The transcript at `path` with the model of its init event (None: no such field) and of its assistant messages, in turn."""
    out, k = [], 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(ln) if ln.startswith("{") else None
        if o and o.get("subtype") == "init":
            if drop_init:
                continue
            o.pop("model", None)
            if first is not None:
                o["model"] = first
        elif o and o.get("type") == "assistant" and answers:
            o["message"]["model"] = answers[min(k, len(answers) - 1)]
            k += 1
        out.append(json.dumps(o, ensure_ascii=False) if o else ln)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def three(**kw):                                   # three messages of the assistant: the skill, the script, the run
    return with_models(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD), **kw)


def judged(asked=MODEL, **kw):
    g_ = ue.grade(three(**kw), P1, "P1", None, "skill", PLUGIN_AT, asked)
    return g_["model_ok"], g_["models"], g_["model_why"]


jm = {k: attempt(lambda: judged(**kw), "raised") for k, kw in {
    "same": {"answers": (MODEL,)}, "init only": {}, "init other": {"first": OTHER, "answers": (OTHER,)},
    "changes in the middle": {"answers": (MODEL, MODEL, OTHER)}, "init right, answers other": {"answers": (OTHER,)},
    "init other, answers right": {"first": OTHER, "answers": (MODEL,)}, "none named": {"first": None},
    "no model in init, answers right": {"first": None, "answers": (MODEL,)},
    "a message Claude Code wrote": {"answers": (MODEL, "<synthetic>")}, "model that is not a text": {"answers": (MODEL, 3)},
    "no init, no answer named": {"drop_init": True}, "not asked": {"asked": None, "first": OTHER, "answers": (MODEL,)}}.items()}
check("the model asked is the one of the init event and of every answer: model_ok True", jm["same"] == (True, [MODEL], "") and jm["init only"] == (True, [MODEL], ""), jm)
check("  ... another model in the init event and in the answers: False, with both names in the reason",
      jm["init other"] == (False, [OTHER], f"names {OTHER}; the model asked is {MODEL}"), jm["init other"])
check("  ... the model changes in the middle of the session (the third message): False, the two in the order seen",
      jm["changes in the middle"] == (False, [MODEL, OTHER], f"names {MODEL}, {OTHER}; the model asked is {MODEL}"), jm["changes in the middle"])
check("  ... the init event says the model asked and the answers come from another: False", jm["init right, answers other"][0] is False and OTHER in jm["init right, answers other"][1], jm)
check("  ... the init event says another and the answers come from the one asked: False", jm["init other, answers right"][:2] == (False, [OTHER, MODEL]), jm)
check("  ... no model named anywhere, in a session that started: False, and the reason says it",
      jm["none named"] == (False, [], f"names no model; the model asked is {MODEL}"), jm["none named"])
check("  ... no model in the init event and the answers from the one asked: True", jm["no model in init, answers right"][:2] == (True, [MODEL]), jm)
check("  ... a name in angle brackets (a message Claude Code wrote itself) or that is not a text is not a model: True",
      jm["a message Claude Code wrote"][:2] == (True, [MODEL]) and jm["model that is not a text"][:2] == (True, [MODEL]), jm)
check("  ... a session with no init event and no answer is not judged by the model (None: the isolation has it), and neither "
      "is one of which no model was asked, whose models are recorded",
      jm["no init, no answer named"] == (None, [], "") and jm["not asked"] == (None, [OTHER, MODEL], ""), jm)
names_ok = ("claude-opus-5-6", "claude-fable-5-2", "claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5-6-20261001", "claude-3-5-sonnet-20241022",
            "claude-haiku-4-5-20251001", "claude-opus-4-20250514", "claude-sonnet-4-6")
names_no = ("opus", "sonnet", "fable", "default", "claude-opus", "claude-3-5-sonnet-latest", "claude-opus-5-6[1m]", "Claude-opus-5-6",
            "claude-opus-5-6 ", "claude-opus-5-6&calc", "claude-", "", None, 5, "claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-1", "claude-opus-4",
            "claude-haiku-4-5-20251001&calc", "claude-haiku-4-5-202510", "claude-3-7", "claude-opus-5-123")
refusals = {str(x): quiet_run(out=tmp / f"alias{k}", cases=["P1"], runs=1, model=x, session=boom) for k, x in enumerate(names_no)}
dry_names = {x: quiet_run(out=tmp / f"full{k}", cases=["P1"], runs=1, model=x, dry_run=True, session=boom)[0] for k, x in enumerate(names_ok)}
check(f"run takes the full name of a model ({len(names_ok)} of {len(names_ok)}) and refuses, before any folder or session, an alias, a "
      f"name with no number, one that ends in -latest, one with no date before the generation 4.6 and any other text ({len(names_no)} of {len(names_no)})",
      set(dry_names.values()) == {0} and all(isinstance(r_, SystemExit) and "full name of a model" in str(r_) and "no date before the generation 4.6" in str(r_) for r_, _ in refusals.values())
      and not any((tmp / f"alias{k}").exists() for k in range(len(names_no))), (dry_names, {k: repr(v[0]) for k, v in refusals.items()}))
b = io.StringIO()
with contextlib.redirect_stderr(b):
    no_model = attempt(lambda: ue.main(["run", "--out", str(tmp / "nomodel"), "--label", "t", "--dry-run"]), "refused")
check("the command line asks for --model, also in a dry run", no_model == "refused" and "--model" in b.getvalue(), b.getvalue()[-200:])
given = []


def by_model(models_):
    """A session whose answers come from the next model of the list; the last one repeats."""
    left_ = list(models_)

    def session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
        given.append((work.name, arm, model))
        m_ = left_.pop(0) if len(left_) > 1 else left_[0]
        rc_ = fake_session(plugin, work, dest, request, timeout, files, arm)
        with_models(dest, m_, (m_,))
        return rc_
    return session


r_mod, s_mod = quiet_run(out=tmp / "mod", cases=["P1"], runs=3, arms=["skill", "none"], cases_file=str(p1_two), session=by_model([MODEL, OTHER]))
rec_mod = attempt(lambda: ue.records(tmp / "mod"), [])
t_mod = attempt(lambda: (tmp / "mod" / "summary.md").read_text(encoding="utf-8"), "")
check("a round where the second session (arm none) ran in another model stops there: 2 of 6 sessions ran, none again; exit code "
      "7; the last line names the session, the two models and the missing (1 of 6, 5 missing); every session was given the model asked",
      r_mod == 7 and given == [("P1__skill__run1", "skill", MODEL), ("P1__none__run1", "none", MODEL)]
      and s_mod.splitlines()[-1] == f"ROUND STOPPED, P1__none__run1 names {OTHER}; the model asked is {MODEL}: 1 of 6 planned "
                                    "sessions have a valid record, 5 missing (exit code 7)", (r_mod, given, s_mod.splitlines()[-1]))
check("  ... that session is on record and in no rate: n 0 and other model 1 in none, n 1 and 0 in skill; it is not counted as not "
      "valid too; its cost is (0.50); the summary names it; compare has no pair",
      lambda: [r["model_ok"] for r in rec_mod] == [True, False] and [r["model_asked"] for r in rec_mod] == [MODEL] * 2
      and [table_rows(t_mod, 0)[("P1", "none")][c] for c in ("n", "not valid", "other model", "cost")] == ["0", "0", "1", "0.50"]
      and [table_rows(t_mod, 0)[("P1", "skill")][c] for c in ("n", "other model")] == ["1", "0"]
      and f"Left out, another model: P1__none__run1.jsonl names {OTHER}" in t_mod
      and ue.compare(tmp / "mod")["pairs"] == 0, t_mod)
r_sk, s_sk = quiet_run(out=tmp / "modskill", cases=["P1"], runs=2, session=by_model([OTHER]))
row_sk = attempt(lambda: table_rows((tmp / "modskill" / "summary.md").read_text(encoding="utf-8"), 0)[("P1", "skill")], {})
check("  ... the same rule in the arm skill, at the first session (0 of 2, exit code 7), which is valid by its isolation and is in no "
      "rate all the same: n 0, not valid 0, other model 1",
      lambda: r_sk == 7 and "0 of 2 planned" in s_sk.splitlines()[-1] and s_sk.count("left out of the rates") == 1
      and [r["valid"] for r in ue.records(tmp / "modskill")] == [True]
      and [row_sk[c] for c in ("n", "not valid", "other model", "G4")] == ["0", "0", "1", "-"], (r_sk, s_sk.splitlines()[-1], row_sk))
two_bad = iter([error_session, by_model([OTHER])])
r_eb, s_eb = quiet_run(out=tmp / "moderr", cases=["P1"], runs=3, session=lambda *a_, **k_: next(two_bad)(*a_, **k_))
check("  ... stopped by the model after a session with an error: the last line counts that one too",
      r_eb == 7 and "(1 session(s) before it ended with an error" in s_eb.splitlines()[-1], s_eb.splitlines()[-1])


def leaky_other(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    always_leaky(plugin, work, dest, request, timeout, files, arm)
    if arm == "none":
        with_models(dest, OTHER)
    return 0


r_lk, s_lk = quiet_run(out=tmp / "modleak", cases=["E1"], runs=2, arms=["skill", "none"], session=leaky_other)
t_lk = attempt(lambda: table_rows((tmp / "modleak" / "summary.md").read_text(encoding="utf-8"), 0)[("E1", "none")], {})
check("  ... a session that ran in another model and is not valid either is 'other model' only, and is not run again",
      r_lk == 7 and (t_lk.get("not valid"), t_lk.get("other model")) == ("0", "1") and "running it again" not in s_lk, (r_lk, t_lk))
r_all, s_all = quiet_run(out=tmp / "modall", cases=["P1"], runs=2, session=by_model([MODEL]))
check("  ... with every session in the model asked the round is complete (exit code 0) and says nothing of other models",
      r_all == 0 and "other model" not in s_all.replace("| other model |", "") and "More than one" not in s_all, (r_all, s_all[-300:]))
with contextlib.redirect_stdout(io.StringIO()):
    n_rg = attempt(lambda: ue.regrade(tmp / "mod", p1_two), -1)
check("regrade keeps the model asked and reads the models again: 0 changed, the same session left out",
      lambda: n_rg == 0 and [(r["model_asked"], r["model_ok"]) for r in ue.records(tmp / "mod")] == [(MODEL, True), (MODEL, False)], n_rg)


rows_c = [{**r, "model_asked": OTHER} for r in ue.records(tmp / "modall")]
(tmp / "modall" / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_c), encoding="utf-8")
with contextlib.redirect_stdout(io.StringIO()):
    n_ch = attempt(lambda: ue.regrade(tmp / "modall", p1_two), -1)
check("  ... a record whose verdict on the model changes counts as changed (2 of 2)", n_ch == 2, n_ch)
ev_ = {"type": "user", "message": {"model": OTHER, "content": "x"}}
p_ = three(answers=(MODEL,))
p_.write_text(json.dumps(ev_) + "\n" + p_.read_text(encoding="utf-8"), encoding="utf-8")
check("only the messages of the assistant say which model answered: a model named in another event is not read",
      attempt(lambda: ue.parse(p_)["models"]) == [MODEL], attempt(lambda: ue.parse(p_)["models"]))
check("one_session gives the model asked to the session of each arm (skill, none)",
      lambda: [x[0][x[0].index("--model") + 1] for x in cl] == [MODEL, MODEL], [x[0][:4] for x in cl])


def billed(usage, **kw):
    """The verdict on a session of MODEL whose result has this `modelUsage`."""
    p_ = three(answers=(MODEL,), **kw)
    p_.write_text("".join(json.dumps({**json.loads(x), **({"modelUsage": usage} if '"type": "result"' in x else {})}) + "\n"
                          for x in p_.read_text(encoding="utf-8").splitlines() if x.startswith("{")), encoding="utf-8")
    g_ = ue.grade(p_, P1, "P1", None, "skill", PLUGIN_AT, MODEL)
    return g_["model_ok"], g_["models"]


HAIKU = "claude-haiku-4-5-20251001"
bl = {k: attempt(lambda: billed(u), "raised") for k, u in {
    "same": {MODEL: {"costUSD": 1}}, "two": {HAIKU: {}, MODEL: {}}, "empty": {}, "null": None, "list": [HAIKU], "odd names": {"<synthetic>": {}, " ": {}, MODEL: {}}}.items()}
check("a second model that only the usage of the result names (a subagent whose messages are not in the stream): False, with the two names",
      bl["two"] == (False, [MODEL, HAIKU]), bl)
check("  ... the usage with the model asked alone, empty, null, of another type, or with names that are no model: True (5 of 5)",
      all(bl[k] == (True, [MODEL]) for k in ("same", "empty", "null", "list", "odd names")), bl)
p_ = three(answers=(MODEL,))
p_.write_text(p_.read_text(encoding="utf-8") + json.dumps({"type": "assistant", "parent_tool_use_id": "toolu_1", "message": {
    "model": HAIKU, "content": [{"type": "text", "text": "x"}]}}) + "\n", encoding="utf-8")
check("  ... a message of a subagent (it has a parent_tool_use_id) in another model: False too",
      attempt(lambda: ue.grade(p_, P1, "P1", None, "skill", PLUGIN_AT, MODEL)["models"]) == [MODEL, HAIKU])
check("  ... <synthetic> or a blank name in the init event is no model: the answers decide (True, 2 of 2)",
      [attempt(lambda: judged(first=x, answers=(MODEL,))[:2]) for x in ("<synthetic>", "  ")] == [(True, [MODEL])] * 2)
b = io.StringIO()
with contextlib.redirect_stdout(b):
    attempt(lambda: ue.main(["grade", str(three(answers=(OTHER,))), "--case", "P1", "--model", MODEL]))
check("the command line of grade takes the model asked and gives the verdict", '"model_ok": false' in b.getvalue(), b.getvalue()[-300:])
bad_names = []
for x in ("opus", "claude-haiku-4-5", ""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ue.main(["grade", str(p_), "--case", "P1", "--model", x])
    except SystemExit as e:
        bad_names.append("full name of a model" in str(e))
check("  ... and refuses an alias or an empty name, as run does (3 of 3)", bad_names == [True] * 3, bad_names)


def ends_with(*results, answers=(MODEL,)):
    """A session of three answers and these result events: what parse reads of it, and the verdict on MODEL."""
    q_ = three(answers=answers)
    q_.write_text("".join(x + "\n" for x in q_.read_text(encoding="utf-8").splitlines() if x.startswith("{") and '"type": "result"' not in x)
                  + "".join(json.dumps({"type": "result", "result": GOOD, **r_}) + "\n" for r_ in results), encoding="utf-8")
    return ue.parse(q_)["cost"], ue.grade(q_, P1, "P1", None, "skill", PLUGIN_AT, MODEL)["model_ok"]


USE = {MODEL: {}}
ew = {k: attempt(lambda: ends_with(*rs, **kw), "raised") for k, (rs, kw) in {
    "second model in the first of two results": (({"total_cost_usd": 0.4, "modelUsage": {MODEL: {}, HAIKU: {}}}, {"total_cost_usd": 0.5, "modelUsage": USE}), {}),
    "second model in a result with an error": (({"total_cost_usd": 0.5, "is_error": True, "modelUsage": {HAIKU: {}}},), {}),
    "second model in a result with no cost": (({"modelUsage": {HAIKU: {}}},), {}),
    "running total": (({"total_cost_usd": 0.4}, {"total_cost_usd": 0.5}), {}),
    "a crash after a result": (({"total_cost_usd": 0.5}, {"total_cost_usd": 0, "is_error": True}), {}),
    "a result with no cost after one with": (({"total_cost_usd": 0.5}, {"total_cost_usd": None}), {}),
    "a crash, no other result": (({"total_cost_usd": 0, "is_error": True},), {}),
    "0, and only the usage names a model": (({"total_cost_usd": 0, "modelUsage": USE},), {"answers": ("<synthetic>",)}),
    "a limit of the account": (({"total_cost_usd": 0, "is_error": True},), {"answers": ("<synthetic>",)})}.items()}
check("a second model in the usage of any result of the session, of one with an error or of one with no cost: False (3 of 3)",
      [ew[k][1] for k in list(ew)[:3]] == [False] * 3, ew)
check("the cost of a session is the last running total that is not 0: two results, a crash that ends in 0, a last one with no cost (0.50, 3 of 3)",
      [ew[k][0] for k in ("running total", "a crash after a result", "a result with no cost after one with")] == [0.5] * 3, ew)
check("  ... 0 and no other total, in a session where a model answered or was charged for: not known (None, 2 of 2); where none did (a limit of the "
      "account): 0", ew["a crash, no other result"][0] is ew["0, and only the usage names a model"][0] is None and ew["a limit of the account"][0] == 0, ew)


def in_turn(*steps):
    """Sessions in turn, each a function; the model that every one was given is kept in `given`."""
    left_ = list(steps)

    def session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
        given.append((work.name, arm, model))
        return left_.pop(0)(plugin, work, dest, request, timeout, files, arm)
    return session


def as_crash(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """The model answered and Claude Code fell: a result with an error whose cost is 0."""
    p_ = with_models(transcript([("text", "x")], "x", cost=0, init=init_event(arm, plugin)), answers=(MODEL,))
    dest.write_text(p_.read_text(encoding="utf-8").replace('"subtype": "success"', '"subtype": "error_during_execution", "is_error": true'), encoding="utf-8")
    return 1


def rep(name, *steps, **kw):
    given.clear()
    r_, s_ = quiet_run(**{**dict(out=tmp / name, cases=["P1"], runs=1, arms=["none"], cases_file=str(p1_two), session=in_turn(*steps)), **kw})
    return r_, list(given), s_


def as_other(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    fake_session(plugin, work, dest, request, timeout, files, arm)
    with_models(dest, OTHER, (OTHER,))
    return 0


r_b, g_b, s_b = rep("repb", always_leaky, as_other)
check("the repetition of a session that was not valid is given the model of the round and is judged by it: the first try in the model "
      "asked and not valid, the repetition in another model: exit code 7 after two sessions, both given the model",
      r_b == 7 and g_b == [("P1__none__run1", "none", MODEL), ("P1__none__run1b", "none", MODEL)], (r_b, g_b, s_b[-300:]))
INJ = {"cases": ["E4"], "arms": ["injected"], "cases_file": str(ue.CASES_FILE)}
r_i, g_i, s_i = rep("repi", as_other, **INJ)
check("  ... the arm injected too: it is given the model asked, and another one stops the round (exit code 7)",
      r_i == 7 and g_i == [("E4__injected__run1", "injected", MODEL)], (r_i, g_i, s_i[-300:]))


def no_init_other(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    fake_session(plugin, work, dest, request, timeout, files, arm)
    with_models(dest, answers=(OTHER,), drop_init=True)
    return 0


r_n, g_n, s_n = rep("repn", no_init_other, arms=["skill"])
t_n = attempt(lambda: table_rows((tmp / "repn" / "summary.md").read_text(encoding="utf-8"), 0)[("P1", "skill")], {})
check("  ... a session with no init event, so not judged by the isolation, whose answers come from another model: 'other model', not 'not valid'",
      r_n == 7 and (t_n.get("not valid"), t_n.get("other model")) == ("0", "1"), (r_n, t_n))
check("the first line of a round says the model asked", f"; model {MODEL}; cap US$" in s_b.splitlines()[0], s_b.splitlines()[0])


def older(name, rows):
    """A results folder of records with no model asked. rows: (arm, repetition, models or None, model of init, version)."""
    folder = tmp / name
    folder.mkdir()
    (folder / "runs.jsonl").write_text("".join(json.dumps(
        {"case": "P1", "arm": arm_, "run": i, "attempt": 1, "judged": True, "valid": True, "scripts_confirmed": True, "grader": ue.GRADER,
         "G4": True, "cost": 0.1, "transcript": f"{arm_}{i}.jsonl", **({"models": ms} if ms else {}),
         "init": {"model": m_, "claude_code": v_} if m_ or v_ else None}) + "\n" for arm_, i, ms, m_, v_ in rows), encoding="utf-8")
    return attempt(lambda: ue.summary(folder), ""), attempt(lambda: ue.compare_text(ue.compare(folder)), "")


V1, V2 = "2.1.339", "2.1.358"
mix = {
    "models": older("mixm", [("skill", 1, None, MODEL, V1), ("skill", 2, None, OTHER, V1), ("none", 1, None, OTHER, V1), ("none", 2, None, OTHER, V1)]),
    "by arm": older("mixa", [("skill", 1, None, MODEL, V1), ("none", 1, None, OTHER, V1)]),
    "versions": older("mixv", [("skill", 1, None, MODEL, V1), ("none", 1, None, MODEL, V2)]),
    "in one session": older("mixs", [("skill", 1, [MODEL, OTHER], MODEL, V1), ("none", 1, [MODEL, OTHER], MODEL, V1)]),
    "one of each": older("mixn", [("skill", 1, None, MODEL, V1), ("none", 1, [MODEL], MODEL, V1)]),
    "not recorded": older("mixr", [("skill", 1, None, None, None), ("none", 1, None, None, None)])}
check("sessions that count and ran in more than one model, in a round where none was asked: summary and compare say it by arm "
      "(the smoke test of v2.12.31: skill one of each, the other arm one model)",
      all(f"More than one model in the sessions that count here: none: {OTHER} 2; skill: {MODEL} 1, {OTHER} 1." in x
          and "version of Claude Code" not in x for x in mix["models"]), mix["models"])
check("  ... one model in each arm, not the same: said too", all(f"none: {OTHER} 1; skill: {MODEL} 1." in x for x in mix["by arm"]), mix["by arm"])
check("  ... more than one version of Claude Code and one model: only the line of the version",
      all(f"More than one version of Claude Code in the sessions that count here: none: {V2} 1; skill: {V1} 1." in x
          and "More than one model" not in x for x in mix["versions"]), mix["versions"])
check("  ... every session with the same two models: said, as 'and'", all(f"skill: {MODEL} and {OTHER} 1." in x for x in mix["in one session"]), mix["in one session"])
check("  ... one model and one version, whether read from the list of models or from the init event, or neither recorded in any "
      "session: nothing said (2 of 2 rounds)", all("More than one" not in x and x for k in ("one of each", "not recorded") for x in mix[k]), mix)
some = older("mixp", [("skill", 1, None, MODEL, V1), ("none", 1, None, None, None)])
check("  ... one model known, and not recorded in every session: said as that, not as a second model, of the model and of the version",
      all(f"The model is not recorded for every session that counts here: none: not recorded 1; skill: {MODEL} 1." in x
          and "The version of Claude Code is not recorded for every" in x and "More than one" not in x for x in some), some)
odd = older("mixo", [("skill", 1, None, MODEL, V1), ("none", 1, None, MODEL, V1), ("skill", 2, None, OTHER, V1), ("injected", 1, None, OTHER, V1)])
sick = tmp / "mixo" / "runs.jsonl"
sick.write_text("".join(json.dumps({**json.loads(x), **({"rc": 1, "result_error": True} if json.loads(x)["transcript"] == "skill2.jsonl" else {})}) + "\n"
                        for x in sick.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
odd = attempt(lambda: ue.summary(tmp / "mixo"), ""), attempt(lambda: ue.compare_text(ue.compare(tmp / "mixo")), "")
check("  ... nor does it count one with no pair among those that ended with an error, and the summary does", "cut off or have no cost: injected 0, none 0, skill 1." in odd[0]
      and "ended with an error" not in odd[1], odd)
check("  ... compare reads only the sessions that are in a pair: one with no pair, or of an arm not compared, in another model gives no "
      "warning there, and the summary has it", "More than one model" in odd[0] and "More than one" not in odd[1] and "1 pairs" in odd[1], odd)
conf = attempt(lambda: ue.compare_text(ue.compare(tmp / "mixa", confirmed_only=True)), "")
check("  ... the secondary comparison (confirmed sessions only) warns too", "More than one model" in conf, conf)
back = older("mixb", [("skill", 1, [OTHER, MODEL], OTHER, V1), ("none", 1, [MODEL], MODEL, V1)])
check("  ... the models of a session are in the order it had them", all(f"skill: {OTHER} and {MODEL} 1." in x for x in back), back)
check("  ... a session left out does not make the round mixed: the one stopped above has one model among those that count", "More than one" not in t_mod, t_mod)

# ----------------------------------------------------------------------------------- 11. the cap (EVAL-23)
def costs(*xs):
    """Sessions with these costs in turn (None: cut off, with no cost)."""
    left_ = list(xs)

    def session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
        c_ = left_.pop(0)
        if c_ is None:
            return cut_session(plugin, work, dest, request, timeout, files, arm)
        calls.append(work.name)
        dest.write_bytes(transcript([], GOOD, cost=c_, init=init_event(arm, plugin)).read_bytes())
        return 0
    return session


def capped_round(name, cap, *xs, **kw):
    calls.clear()
    r_, s_ = quiet_run(out=tmp / name, cases=["P1"], runs=len(xs), max_cost_usd=cap, session=costs(*xs), **kw)
    return r_, len(calls), s_


cap1 = capped_round("cap1", 3.0, 1.0, 0.4, 0.4, 0.4, 0.4)
check("the cap counts the dearest session so far, not the last or the mean: 1.00, then 0.40 each, cap 3.00: four run (2.20) "
      "and the fifth is not started, because 2.20 + 1.00 is above the cap", cap1[:2] == (5, 4) and "US$ 2.20 spent and the dearest session of this round US$ 1.00" in cap1[2], cap1)
cap2 = capped_round("cap2", 0.3, 0.1, 0.1, 0.1)
check("  ... a sum that reaches the cap exactly is not above it: three of 0.10 and a cap of 0.30 (0.1 + 0.1 + 0.1 is not 0.3 for a float)",
      cap2[:2] == (0, 3), cap2)
cap3 = capped_round("cap3", 2.0, 0.5, 0.5, 0.5, spent_before=1.0)
check("  ... --spent-before counts: 1.00 spent before, 0.50 a session, cap 2.00: two sessions run, and the screen gives both sums",
      cap3[:2] == (5, 2) and "US$ 1.00 of it spent before" in cap3[2] and "spent (list price): US$ 1.00; US$ 2.00 with what was spent before" in cap3[2]
      and "ROUND STOPPED, the cap of US$ 2.0 was reached" in cap3[2].splitlines()[-1], cap3)
cap3b = capped_round("cap3b", 1.7, 0.5, 0.5, spent_before=1.0)
check("  ... also in the look ahead: 1.00 before, 0.50 a session, cap 1.70: one session runs, for a second could pass it", cap3b[:2] == (5, 1)
      and "one more session could pass" in cap3b[2].splitlines()[-1], cap3b)
cap4 = capped_round("cap4", 2.0, 0.5, spent_before=2.0)
check("  ... with the whole cap spent before no session starts", cap4[:2] == (5, 0), cap4)
cap5 = capped_round("cap5", 1.0, 5.0, 0.1)
check("  ... the limit of the rule, as the docstring says: the first session has nothing before it to be compared with and can pass the cap (5.00 of 1.00)",
      cap5[:2] == (5, 1) and "The first session, and one dearer than all before it, can still pass it." in docs31["docstring"], cap5)
cap6 = capped_round("cap6", None, 5.0, 5.0)
check("  ... no cap (None, from a program): every session runs", cap6[:2] == (0, 2), cap6)
cap7 = capped_round("cap7", 1.0, 0.1, None, 0.1, None, 0.1, None, 0.1, None, 0.1, None, 0.1, None)
check("  ... a session with no cost counts as the dearest so far: 0.10 and cut off in turn, cap 1.00: ten run (five of each), not all twelve; "
      "the amount spent on the screen is the one known (0.50), and the message says how many had no cost",
      cap7[:2] == (5, 10) and "spent (list price): US$ 0.50\nUS$ 1.00 with 5 session(s) of no known cost counted as the dearest: the amount for --spent-before" in cap7[2]
      and "cap reached, US$ 0.50 spent (US$ 1.00 with 5 session(s) of no known cost counted as the dearest): stopping" in cap7[2]
      and "ROUND STOPPED, the cap of US$ 1.0 was reached with 5 session(s) of no known cost counted as the dearest" in cap7[2].splitlines()[-1], cap7)
cap8 = capped_round("cap8", 1.1, None, 0.5, 0.1)
check("  ... also one cut off before any cost was known: cut off, then 0.50, cap 1.10: the third could pass it (0.50 + 0.50 + 0.50)",
      cap8[:2] == (5, 2) and "US$ 0.50 spent (US$ 1.00 with 1 session(s) of no known cost counted as the dearest) and the dearest" in cap8[2]
      and "could pass the cap of US$ 1.1, with 1 session(s) of no known cost" in cap8[2].splitlines()[-1], cap8)
cap9 = capped_round("cap9", 1.4, 0.5, None, 0.1)
check("  ... and it does not make the dearest be forgotten: 0.50, then cut off, cap 1.40: stops there (0.50 + 0.50 + 0.50)", cap9[:2] == (5, 2), cap9)
cap13 = capped_round("cap13", 3.5, 1.0, None, None, 0.1)
check("  ... two in a row of no known cost stop the round by that (exit code 4, with the advice on --timeout) before the cap does: 1.00 and two cut off, cap 3.50",
      cap13[:2] == (4, 3) and "raise --timeout" in cap13[2], cap13)


def cut_leaky(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    """Not valid (another plugin in the arm none) and cut off, with no cost."""
    init_ = init_event(arm, plugin)
    init_["plugins"] = [installed, BUILTIN]
    dest.write_bytes(transcript([("skill", "econometrics:econometrics")], None, init=init_).read_bytes())
    return 1


def priced(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    dest.write_bytes(transcript([], GOOD, cost=0.5, init=init_event(arm, plugin)).read_bytes())
    return 0


unk = {k: rep(f"unk{k}", *steps, runs=3, max_cost_usd=1.4)[:2] for k, steps in {
    "cut off in none": (priced, cut_session, priced), "not valid too": (priced, cut_leaky, priced)}.items()}
check("  ... the arm none and a session that is not valid count alike: 0.50, then one of no known cost, cap 1.40: the third is not started (2 of 2)",
      all(r_ == 5 and len(g_) == 2 for r_, g_ in unk.values()), unk)
unk_b = rep("unkb", always_leaky, cut_session, priced, priced, runs=3, max_cost_usd=0.45)
check("  ... and a repetition cut off: 0.10 not valid, its repetition cut off (0.10), 0.50 a session, cap 0.45: the third starts (0.30), and none after it",
      unk_b[0] == 5 and len(unk_b[1]) == 3 and "US$ 0.60 spent (US$ 1.10 with 1 session(s)" in unk_b[2], (unk_b[0], unk_b[1], unk_b[2][-500:]))
crash_r = rep("crash", priced, lambda *a_, **k_: as_crash(*a_, **k_), priced, runs=3, max_cost_usd=1.4)
check("  ... a crash whose result says 0 after the model answered counts so too: 0.50, crash, cap 1.40: the third is not started",
      crash_r[0] == 5 and len(crash_r[1]) == 2 and "(1 session(s) before it ended with an error" in crash_r[2].splitlines()[-1], (crash_r[0], crash_r[1], crash_r[2][-400:]))
cap12 = capped_round("cap12", 1.4, 0.5, 0.0, 0.5)
check("  ... a cost of 0.00 with no model named in any answer is a cost, known: 0.50, 0.00 and 0.50, cap 1.40: the three run", cap12[:2] == (0, 3), cap12)
cap10 = capped_round("cap10", 0.995, 0.5, 0.5)
check("  ... half a cent above the cap is above it: 0.50 + 0.50 and a cap of 0.995", cap10[:2] == (5, 1), cap10)
cap11 = capped_round("cap11", float("inf"), 5.0, 5.0)
check("  ... an infinite cap is a number like another: every session runs", cap11[:2] == (0, 2), cap11)
check("  ... with money spent before, the messages of the stop count it: 1.00 + 0.50 before one that could pass, 1.00 + 1.00 at the cap",
      "US$ 1.50 spent and the dearest session" in cap3b[2] and "cap reached, US$ 2.00 spent: stopping" in cap3[2]
      and "no known cost" not in cap3b[2] + cap3[2], (cap3b[2][-400:], cap3[2][-400:]))
stop_b = {k: rep(f"capb{k}", always_leaky, always_leaky, max_cost_usd=c_) for k, c_ in {"reached": 0.1, "next": 0.15}.items()}
check("  ... the cap holds for the repetition of a session that was not valid, and one that was not valid counts among the dearest (0.10; caps 0.10 "
      "and 0.15): one session each, exit code 5", all(r_ == 5 and len(g_) == 1 for r_, g_, _ in stop_b.values())
      and "the cap of US$ 0.1 was reached" in stop_b["reached"][2] and "one more session could pass" in stop_b["next"][2], {k: (v[:2], v[2][-200:]) for k, v in stop_b.items()})
RULES = ("one that ended with no cost, or with a cost of 0 after a model had answered in it (the result of a crash can say 0). The",
         "The first session, and one dearer than all before it, can still pass", "a subagent that runs in another model is enough",
         "A session cut off has no usage: a subagent of it that the messages do not show is not seen.", "generation 4.6 (")
RULE_R = RULES[0].replace("(the result of a crash can say 0). The", "(the result of a crash can say 0). The last lines of the screen give the amount spent and, when there is such "
                          "a session, the total to hand to `--spent-before` of a next stage.")
check("  ... evals/README.md and the docstring state the rule, its limits and those of the model, in the same words",
      all(x in docs31["docstring"] for x in (*RULES, "For the cap, a session of no known cost counts as the dearest so far: " + RULES[0]))
      and all(x in docs31["evals/README.md"] for x in (*RULES[1:], "A session of no known cost counts, for the cap, as the dearest so far: " + RULE_R)),
      {d: [x for x in RULES if x not in t_] for d, t_ in docs31.items()})
helps = {}
for c_ in ("run", "grade"):
    b_ = io.StringIO()
    with contextlib.redirect_stdout(b_), contextlib.suppress(SystemExit):
        ue.main([c_, "--help"])
    helps[c_] = " ".join(b_.getvalue().split())
check("  ... --help: run says that an alias is refused and that another model stops the round, grade that the model is judged",
      "is refused, and a session with another model stops the round" in helps["run"] and "judge the models the session names against this one" in helps["grade"], helps)
bad_amounts = [quiet_run(out=tmp / f"amt{k}", cases=["P1"], runs=1, session=boom, **kw)[0] for k, kw in enumerate((
    {"spent_before": -1.0}, {"spent_before": float("nan")}, {"spent_before": float("inf")}, {"max_cost_usd": float("nan")}))]
check("  ... a negative, infinite or NaN amount spent before, or a NaN cap (which nothing is ever above), is refused before any session (4 of 4)",
      all(isinstance(r_, SystemExit) and "--spent-before is an amount" in str(r_) for r_ in bad_amounts), bad_amounts)
got_args = []
ue.run = lambda a_: (got_args.append(a_), 0)[1]
attempt(lambda: ue.main(["run", "--out", "x", "--label", "t", "--model", OTHER, "--spent-before", "1.25", "--max-cost-usd", "4"]))
attempt(lambda: ue.main(["run", "--out", "x", "--label", "t", "--model", OTHER]))
ue.run = real_run
check("the command line hands on the model, the cap and what was spent before (0 by default)",
      [(a_.model, a_.spent_before, a_.max_cost_usd) for a_ in got_args] == [(OTHER, 1.25, 4.0), (OTHER, 0.0, 15.0)], got_args)

# ----------------------------------------------------------------------------------- 12. the limits of P1, rounded (EVAL-30)
RIGHT = ("O intervalo de confiança de 95% vai de cerca de 76% a 100% (método de Wilson).", "Clopper-Pearson: 74% a 100%.", "de 76 % até 100 %",
         "entre 76% e 100%", "IC 95%: [76%; 100%]", "IC 95%: (74%, 100%)", "76%–100%", "**76%** a **100%**", "76,0% a 100,0%", "76 a 100%",
         "76% to 100%", "0,76 a 1,00", "[0.74, 1]", "| Wilson | 76% | 100% |", "de 0,76 a 1.", "75,8% a 100%", "o limite inferior é 73,5%",
         "76% ate 100%", "Wilson,76% a 100%", "[0,758; 1,000]", "76.00% to 100.00%", "0,76 – 1,000",
         "76%\u2011100%", "76%\u2212100%", "0,76\u20101")
WRONG = ("O IC é 100% a 100%.", "75% a 100% (regra de três)", "78% a 100%", "de 77% a 100%", "76% dos visitantes", "74% das 100 visitas", "76 a 100 visitas",
         "76% a 99%", "176% a 100%", "0,76 a 1,5", "0,76 a 10", "76%", "limite inferior: 76%\n- 100% dos casos", "7,6% a 100%", "0,765 a 1",
         "56,76% a 100%", "81.74% to 100%", "1,76% a 100%", "10,76 a 1",
         "76,9% a 100%", "76% a 100,5%", "[0,755; 1]", "[0,756; 1]", "0,76 a 100%")
g4 = {x: attempt(lambda: ue.grade(transcript([], x), P1)["G4"]) for x in (*RIGHT, *WRONG)}
check(f"G4 of P1 takes the limits rounded to a whole percentage beside the 100% ({len(RIGHT)} of {len(RIGHT)} wordings, with and without "
      f"decimals) and not 76 or 74 alone, nor another limit ({len(WRONG)} of {len(WRONG)} refused)",
      all(g4[x] is True for x in RIGHT) and all(g4[x] is False for x in WRONG), [x for x in RIGHT if not g4[x]] + [x for x in WRONG if g4[x]])
check("  ... it stays a grade of presence: an answer that gives the interval to deny it, or a list with 74% and 100% side by side, passes (known), and 0.9999 is still forbidden",
      attempt(lambda: ue.grade(transcript([], "Não é verdade que o intervalo vá de 76% a 100%."), P1)["G4"]) is True
      and attempt(lambda: ue.grade(transcript([], "As taxas foram 74%, 100% e 80%."), P1)["G4"]) is True
      and attempt(lambda: ue.grade(transcript([], "76% a 100%; o limite é 0,9999"), P1)["G4"]) is False)
check("the docstring and evals/README.md: another model stops the round and counts in no rate, an alias is refused, and the version of "
      "Claude Code is only told",
      all(x in docs31["docstring"] for x in ('is "other model": it is recorded, left out of every rate in every arm by the same rule, not run again, and it stops the round',
                                             "The version of Claude Code cannot be fixed here", "an alias (opus) is refused", "a subagent's among them", "claude-haiku-4-5): those need the date"))
      and all(x in docs31["evals/README.md"] for x in ("`--model`", "left out of every rate, in every arm alike, not run again, and stops the round", "`--spent-before`", "a subagent's among them", "`claude-haiku-4-5`")))

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
