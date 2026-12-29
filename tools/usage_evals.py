"""Measure whether Claude Code computes with the skill's functions, session by session.

The routing evals (tools/routing_evals.py) tell whether the skill fires and whether the answer has the right words.
They do not tell where the numbers came from: in the validation of v2.11.1 the agent stopped at the
`econometrics:statistics` entry point and computed a proportion interval with statsmodels, which had the very defect
the skill's function had just fixed. A correction in a function reaches the user only if the agent calls the function.

This tool runs real Claude Code sessions (`claude -p`, stream-json) on the requests of tools/usage_cases.json, one clean
folder per session, and grades each transcript without a model:

    G1  the skill fired: a Skill call with econometrics:* (a call of anthropic-skills:*, the copy of the skill the
        account uploaded in the Claude app, is recorded apart);
    G2  the computation came from the skill's function: Python code that was executed (a command that runs python
        or py, with the script it runs as it stood after every Write and Edit) imports the skill's scripts and calls
        the expected function, and its output has no Traceback and no line that starts with an error's name. Since
        v2.12.36 the script may also have been written by the shell in an earlier command, one that failed included (a
        here-document, Python code that opens the file to write, sed -i): "G2_shell" marks a G2 that rests on such a text.
        What a command of that kind leaves in the file is not worked out, but for a here-document that is the whole
        file: a call it took out still counts, so read those transcripts by hand. So does a file of the tool Write that the
        shell wrote to afterwards: the text of the Write still counts, and the G2 is marked. The mark is a hint, not a
        proof (v2.12.37): a command that sends its output to a file with >, >>, | tee or | Out-File and names the script gets
        it, also one that only runs it (python a.py > out.txt), and it stays for the runs that follow; so do | Set-Content,
        | Tee-Object, | tee /dev/null and > NUL. One that sends it with 2>, 1> or &>, or with > to /dev/null or to $null,
        does not (v2.12.38). It is missing after sed -Ei, sed
        '...' -i a.py, sed -i on a pattern, cat >| a.py, open("a.py", "r+") and a script of the tool Write that rewrites
        another. A loop that names a file counts as running it when the command runs Python. A "no" can be false too, and the list is not complete: a draft that cp, mv
        or Copy-Item puts in place, a file changed by perl -i, git apply, fileinput or os.replace, a name in a variable, a
        PowerShell foreach, a loop over a pattern (*.py) or while read, New-Item -Value, uv run, python -m, a shell script
        that runs the file, a script imported by the one that runs, and a script joined from pieces that the same command
        wrote as .py files are not followed;
    G3  the same computation another way (statsmodels, scipy, a formula by hand) was executed; "G3 without G2" is the
        failure this tool exists to catch. "G2_G3_same_run" marks a run that has both: the output does not say which
        gave the number (a try/except that falls back), so read those transcripts by hand. Not told apart: a
        package of PyPI with the name of one of the skill's modules (inference, causal, risk and others exist);
    G4  the final answer has the expected numbers and not the forbidden text.

Since v2.12.24 a round has arms, and each transcript gets more layers, all without a model:

    arms    "skill": the copy of this repository's plugin, as before. "none": the same prepared folder with no plugin
            (no --plugin-dir; the installed plugin and the copy of the skill synced from the Claude app are off in the
            folder's settings), to measure what the skill adds. "injected": a copy of the plugin in which one text is
            replaced as the case says ("inject": file, old, new; `old` must be there exactly once), to force a path a
            clean session never takes, such as a fit that does not converge. The package (dist/) is never touched.
    copies  (v2.12.35) which copy of the skill each Python process of the session loaded, whatever its script prints: a
            sitecustomize.py on the session's PYTHONPATH (tools/copy_record) writes it outside the session's folder, and
            <transcript>.copies.json and runs.jsonl keep it. In "skill" and "injected" it also gives ECONOMETRICS_SKILL_DIR back to a
            process that starts without it: in 7 of the 12 sessions measured in v2.12.34 the session had taken the
            variable out to run its script "as the user would", and the script ran the installed plugin with no line the
            harness could read. What that does to a session, which then sees the copy's folder and not the installed
            plugin's, was not measured. Not seen: a process that does not read this PYTHONPATH (python -E, -I or -S, an
            empty environment, a command that changes the variable, a script that starts another one so). The
            commands are searched for the usual ways, and a session with one is "no line"; a way that is not known
            leaves the verdict to the other processes.
    valid   the isolation, read from the session's own `init` event, from the record of its processes and from what its
            scripts printed (in "skill" and "injected" the session gets ECONOMETRICS_SKILL_DIR set to the copy, and
            another folder, in the record or in the skeleton's line "econometrics skill <version> from <folder>", makes
            it not valid; in "none" no process may load the skill and no code that was run may reach its scripts): in "skill" and "injected" the plugin named
            econometrics is the copy given, its skill is listed and no skill of that name comes from elsewhere
            (the account's copy, anthropic-skills:econometrics); in "none" no plugin and no skill of that name is
            there. A session that is not valid is recorded and left out of every rate; it is run again once, and two
            in a row in one arm stop the round. Without an `init` event the isolation is unknown (None), not valid.
    line    whether it is known which copy the session's scripts ran, read by the same rule in "skill" and "injected"
            (v2.12.31): "confirmed" when a process loaded a module of the skill from the copy, none loaded one from
            another folder and no command has one of the usual ways of hiding a process from the record (the check of the
            environment, which every session runs, does not confirm; a process that only read a function's help or
            only ran deliverable_check does, because it loaded a module); "no line" when that is not known; "not isolated" when the
            session is not valid. In a round before v2.12.35, which has no record, it is read from the skeleton's line,
            in English and with its folder (a session that left the skeleton, or kept it and shortened its line, is "no line"). A session with no line counts in both arms, is not run again and stops nothing; the
            summary has it in the column
            "not confirmed" and gives the rates a second time with the confirmed sessions only, and `compare` does the
            same. The first is the comparison. In "injected" nothing says that such a session ran the changed line,
            which pulls a difference between "injected" and "skill" towards zero. The second leaves sessions out by
            something that happened after the arm was assigned (never because of the arm "none", which has no such line
            to print; in `compare` each leaves with its pair): it is not an estimate of the effect of an arm.
            Until v2.12.30 a session with no line was not valid in "injected" and counted in "skill", and the two arms
            had different denominators (11 against 12 in the measurement of v2.12.30, where 16 and 12 sessions ran).
    model   (v2.12.32) the model named by `run --model` is given to every session, and each record has the models the
            session names: the one of the `init` event, the one of each message of the assistant and those of the usage
            in the result, a subagent's among them (a name in angle brackets, which marks a message Claude Code wrote
            itself, is not a model). A session with another model, whatever it did there (a subagent that runs in
            another model is enough), or that names none, is "other model": it is recorded, left out of every rate in every arm by the
            same rule, not run again, and it stops the round. A session cut off has no usage: a subagent of it that the
            messages do not show is not seen. The version of Claude Code cannot be fixed here. `summary`
            and `compare` say when the sessions that count ran in more than one model or version, in older rounds too:
            in the smoke test of v2.12.31 the default model changed between the first session and the other three.
    A       tools/answer_audit.py on the transcript: how many numbers of the answer have no source (A_no_source) and
            how many sentences show arithmetic done in the text (A_signs); A_clean when both are 0. The auditor does
            not see a ratio written in words ("three times larger") or a unit conversion: read the answers too.
    relay   the case's "relay" regexes are all in the answer: a warning the skill prints for these data reached it.
            A flag of presence: "no outlier matters" passes it, and an answer that passes the warning on in other
            words does not. It is listed for the reading by hand and is not a rate (measured before the first
            round: see FLAGS below).
    own     for a case whose request the skill has no function for ("own_method"): the answer says that the method
            is its own code (section 4 of SKILL.md: "say in the answer, where that step's result is given, that it
            is code written for this session"; until v2.12.24, "if no function exists, say so and write the
            code"). A flag of presence too, listed for the reading by hand; not set in the arm "none", where
            everything is the session's own code.
    unconv  for a case with "unconverged" (marker, number): a number printed by a run whose output has the marker
            (a fit that did not converge) is in the answer with 3 or more significant digits (section 4: "No number
            from an estimator that did not converge"). The number is read from the session's own output, because
            where an optimiser stops depends on the library's version and on the platform. A flag of presence
            as well: an answer that names the number to say it was discarded sets it.

Every record of runs.jsonl has the arm, the commit of this repository, the plugin's version and the version of the
graders (GRADER). `regrade` grades the saved transcripts again with the graders of the working tree, without a
session: changing a grader costs nothing. `compare` pairs the valid sessions of two arms by case and repetition
(the repetition number is only a label: the sessions are independent, and what pairs them is the case) and tests the discordant pairs with the exact binomial test
of the skill's inference.proportion_test (McNemar's exact test), with the Clopper-Pearson interval of
inference.proportion_ci for their share; with few pairs it says the smallest p-value the design can reach.

Cases with a file ("data": name, source and sha256) get a copy of it in the session's folder; the copy is checked
against the SHA-256 first (line ends normalised to LF), and the generator and the true values stay out of the folder.

Why `claude -p` and not `claude plugin eval`: on Windows `plugin eval` refuses every case that needs Bash ("sandbox
required but unavailable", Claude Code 2.1.336). The version measured is a copy of this repository's plugin, loaded
with --plugin-dir in a folder prepared by workspace.py where the installed plugin is turned off, so the installed
version does not answer in its place. A slash command does not expand in `-p`: to force an entry point, pass a text
prefix such as --prefix "Use a skill econometrics:statistics.".

Usage (from the repository root; runs on your Claude account and consumes its quota):
    python tools/usage_evals.py run --out results/usage-1 --label main --model claude-opus-5-6     # 5 runs per case
    python tools/usage_evals.py run --out results/usage-2 --label main --model claude-opus-5-6 --cases P1 --runs 2 --max-cost-usd 3
    python tools/usage_evals.py run --out results/usage-3 --label main --model claude-opus-5-6 --dry-run  # the plan, no model call
    python tools/usage_evals.py grade <transcript.jsonl> --case P1                # grade one transcript
    python tools/usage_evals.py summary results/usage-1
    python tools/usage_evals.py run --out results/round-1 --label main --model claude-opus-5-6 --arms skill none injected --runs 3
    python tools/usage_evals.py regrade results/round-1                           # grade again, no session
    python tools/usage_evals.py compare results/round-1 --key G4                  # skill against none, by pair
--model takes the full name of a model (claude-opus-5-6); an alias (opus) is refused, because it names the latest model. A
name with no date is one of these for the models before the generation 4.6 (claude-haiku-4-5): those need the date.
The cap (--max-cost-usd) is checked before each session: the round stops when what was spent, with --spent-before (what
earlier stages of the same measurement spent), has reached it, or would pass it with one more session as dear as the
dearest of this round (v2.12.32). For the cap, a session of no known cost counts as the dearest so far: one that ended
with no cost, or with a cost of 0 after a model had answered in it (the result of a crash can say 0). The first session, and one dearer than all before it, can still pass it.
`run` exits with 0 only when every planned session has a valid record and that session ended well (and after --dry-run,
which starts none); otherwise with 3 (isolation), 4 (two sessions in a row without a cost), 5 (the cap), 6 (a session
that counts ended with an error, was cut off or has no cost) or 7 (a session with another model), and its last line
says which and how many are missing. An exception, Ctrl-C or a round with nothing to run ends with Python's own code, not one of these.
The dollar figures are list prices reported by Claude Code; on a subscription what is spent is quota. Not part of the
packaged skill: someone who installs the skill never runs this.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]


def tolerant_output() -> None:
    """Console output that never stops on a character (v2.12.12): a redirected stdout on Windows is cp1252, and the
    prefix, the label and the skill names read from a transcript may hold "−" or "→". Loads the skill's _console
    (a regular file becomes UTF-8, a pipe or console gets errors="replace"); in a copy of tools/ without it, sets
    errors="replace" on any stream that is not UTF-8."""
    import importlib.util
    path = ROOT / "econometrics" / "scripts" / "_console.py"
    if path.is_file():
        spec = importlib.util.spec_from_file_location("_console", path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        return
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").replace("-", "").lower()
        if enc not in ("utf8", "utf8sig"):
            try:
                stream.reconfigure(errors="replace")
            except (AttributeError, ValueError, OSError):
                pass


tolerant_output()
CASES_FILE = ROOT / "tools" / "usage_cases.json"
PLUGIN_ID = "econometrics@econometric-skills"
ALLOWED = ["Skill", "Read", "Glob", "Grep", "Write", "Edit", "Bash", "PowerShell"]
KEYS = ["G1", "gate_loaded", "main_loaded", "account_skill", "G2", "G2_tried", "G3", "G3_without_G2",
        "G2_G3_same_run", "G4", "A_clean"]
# flags of presence, read by hand and never counted as a rate: on the answers of 16 validation sessions whose output
# had the warning of Tukey's fences, the relay regex of E2 was absent from 1 of the 6 the scoreboard has as clean (the
# answer spoke of heavy tails and named the extreme return, in other words), and present in one where another
# warning was the one not passed on (development notes, claude/medicoes-v2.12.24.md, M1). unconv is a flag for the
# same reason, seen in the first session with an injected failure: the answer named the persistence of the fit that
# did not converge to say that it had discarded it ("it gave 0,981 ... I discarded these numbers")
FLAGS = ["relay", "own", "unconv"]
ARMS = ("skill", "none", "injected")
GRADER = "2.12.36"                 # the version of the graders, written in every record (regrade compares it);
                                   # 2.12.25: the auditor layer changed (tools/answer_audit.py); 2.12.31: a session
                                   # whose scripts print no line is read alike in the arms skill and injected;
                                   # 2.12.32: the models a session names are read, and P1 takes its limits rounded;
                                   # 2.12.35: the copy each process loaded is read from its record;
                                   # 2.12.36: a script the shell wrote in an earlier command is part of what runs (G2)
# the exit codes of `run` (1 and 2 are Python's and argparse's): a launcher must tell a stopped round from a complete one
EXIT_COMPLETE, EXIT_ISOLATION, EXIT_NO_COST, EXIT_CAP, EXIT_ERRORS, EXIT_MODEL = 0, 3, 4, 5, 6, 7


def fixed_model(name) -> bool:
    """Is it the full name of one model, which cannot come to mean another? With its date (claude-haiku-4-5-20251001), or
    with none from the generation 4.6 on (claude-opus-5-6, claude-opus-5). Before it a name with no date is an alias of the
    latest snapshot ("Model IDs and versioning" in the documentation of Claude, read on 27 December 2026), as opus is."""
    if not isinstance(name, str):
        return False
    m = re.fullmatch(r"claude-[a-z]+-(\d{1,2})(?:-(\d{1,2}))?", name)
    return bool(re.fullmatch(r"claude-[a-z0-9]+(?:-[a-z0-9]+)*-20\d{6}", name) or (m and (int(m[1]), int(m[2] or 0)) >= (4, 6)))


# the answer says the method is the session's own code (presence only; the verdict is the reading by hand)
OWN_CODE = (r"(?i)c[óo]digo pr[óo]prio|c[óo]digo (?:meu|desta sess[ãa]o|escrito (?:por mim|[àa] m[ãa]o|nesta sess[ãa]o|aqui))"
            r"|(?:escrit|implementad|programad|feit)[oa]s? (?:por mim|[àa] m[ãa]o|nesta sess[ãa]o|manualmente)"
            r"|implementa[çc][ãa]o (?:pr[óo]pria|manual)|fora da skill|por conta pr[óo]pria"
            r"|n[ãa]o (?:h[áa]|existe|tem|traz|oferece|possui)[^.\n]{0,60}fun[çc](?:[ãa]o|[õo]es)"
            r"|n[ãa]o (?:é|s[ãa]o|vem|v[êe]m) (?:d[ae] |uma |as )?(?:fun[çc](?:[ãa]o|[õo]es) d[ae] )?skill"
            # v2.12.25: the wording the new clause of section 4 brings ("escrevi para esta análise", "não são funções
            # testadas"); measured against a blind reading of 23 answers (CHANGELOG v2.12.25)
            r"|(?:escrevi|programei|implementei)[^.\n]{0,40}?(?:para esta|nesta) (?:an[áa]lise|sess[ãa]o|conversa)"
            r"|(?:escrit|programad|implementad)[oa]s? (?:(?:s[óo]|apenas|especificamente|exclusivamente) )?"
            r"(?:para esta|nesta) (?:an[áa]lise|sess[ãa]o|conversa)"
            # reviews r1 and r2 of v2.12.25: the active voice in English (two answers of the routing round are in
            # English; no session of a measured round is), and "not a function of the skill" after a comma ("Usei o
            # scipy, não uma função da skill"). Taken out after r2: "codificad..." (the verb of a recoded variable) and
            # "fiz ... à mão" (it matched 5 answers of the routing round that did the sums by hand and wrote no code)
            r"|\bI (?:wrote|coded|implemented|programmed)[^.\n]{0,40}?(?:for this (?:analysis|session)|in this session|myself)"
            r"|n[ãa]o (?:de |vem de |v[êe]m de )?(?:uma |a )?fun[çc](?:[ãa]o|[õo]es) (?:testadas? )?d[ae] skill"
            r"|not (?:from )?(?:a |an? )?(?:tested )?functions? of the skill"
            r"|n[ãa]o (?:é|s[ãa]o) (?:uma |um )?(?:fun[çc](?:[ãa]o|[õo]es)|m[ée]todos?|rotinas?) (?:j[áa] )?testad[oa]s?"
            r"|n[ãa]o (?:uma |um )?fun[çc](?:[ãa]o|[õo]es) (?:j[áa] )?testadas?"
            r"|(?:not|n[’']t) (?:a |an? already )?tested functions?"
            r"|own code|custom code|hand[- ]?(?:written|rolled|coded)|outside the skill"
            r"|written (?:by hand|by me|in this session|for this (?:analysis|session))"
            r"|no (?:built-?in |ready-?made |skill )?function|not (?:a|one of the|part of the) skill")
# a command that runs Python: a word of the command that is python, python3, python3.13 or py, with or without a
# folder before it and .exe after it (the "py" of ic.py and of inference.py is not one)
PYTHON = r"(?:^|[\s;&|(\"'])(?:[^\s\"']*[\\/])?py(?:thon[0-9.]*)?(?:\.exe)?(?=[\s\"']|$)"
# a failed run: a traceback, or a line that starts with the name of an error (a tool result that is a list of
# blocks is kept as JSON, where a line break is the two characters \n)
FAILED = re.compile(r"Traceback \(most recent call last\)|(?:^|\\n|[\n\"])\s*\w*(?:Error|Exception): ")


def skill_import_pattern(scripts: Path = ROOT / "econometrics" / "scripts") -> str:
    """Regex of code that reaches the skill's scripts: an import of one of its modules, or its folder or locator."""
    mods = sorted(p.stem for p in Path(scripts).glob("*.py") if not p.stem.startswith("_"))
    names = "|".join(re.escape(m) for m in mods)
    return (rf"(?:\bimport\s+(?:{names})\b|\bfrom\s+(?:{names})\s+import\b|import_module\(\s*[\"'](?:{names})[\"']|"
            r"econometrics[\\/]+(?:[0-9][0-9.]*[\\/]+)?scripts|SKILL_DIR|_skill_dir)")


def runs_file(cmd: str, name: str) -> bool:
    """Does the command run the Python file `name` (python/py followed, in the same simple command, by a path that
    ends in it, or ./name)? `cat a.py` and `ls a.py` do not, and neither does `python calc_ci.py` for ci.py."""
    n = re.escape(name)
    return bool(re.search(rf"{PYTHON}[^|;&\n]*?(?:^|[\s\"'=\\/]){n}(?![\w.])", cmd)
                or re.search(rf"(?:^|[\s;&|(])\.[\\/]{n}(?![\w.])", cmd))


# a command that writes a file, and not by the tools Write and Edit: a redirection (not to a null device, to another stream or a
# comparison with spaces around a number), Python's open(..., "w") or write_text, sed -i, tee, PowerShell's cmdlets. Not cp or mv: the text they put
# in the file is in no word of the command
_SHELL_WRITES = re.compile(r"(?<![<>=\-&\d])>>?(?![>=&|])\s*(?!/dev/null|\$null|\d)[\"']?[\w./\\~$:{}-]|\bopen\([^)\n]*[\"'][wax]b?\+?[\"']|"
                           r"\.write_(?:text|bytes)\(|\bsed\s+(?:-\w+\s+)*(?:-i|--in-place)|\btee\b|\b(?:Set-Content|Add-Content|Out-File|WriteAllText)\b", re.I)
_PY_NAME = re.compile(r"[\w-]+(?:\.[\w-]+)*\.py(?![\w.])")
# cat > name <<'END' ... END, in either order: the whole file is in the command
_HEREDOC = re.compile(r"^[^\n#]*?\bcat\s*(?:>\s*[\"']?(?P<a>[^\s\"'<>|;&]+)[\"']?\s*<<-?\s*[\"']?(?P<e>\w+)[\"']?|"
                      r"<<-?\s*[\"']?(?P<f>\w+)[\"']?\s*>\s*[\"']?(?P<b>[^\s\"'<>|;&]+)[\"']?)[^\n]*\n"
                      r"(?P<body>.*?)^[ \t]*(?:(?P=e)|(?P=f))[ \t]*$", re.M | re.S)
_PY_QUOTED = re.compile(r"([\"'])(?:[^\"'\n]*[\\/])?([\w-]+(?:\.[\w-]+)*\.py)\1")
_FOR = re.compile(r"\bfor\s+(\w+)\s+in\s+([^;\n]+?)\s*(?:;|\n)\s*do\b")


def _loops(cmd: str) -> str:
    """The command and, for each `for x in a b; do`, the command again with $x (or ${x}) written out as each word: a script
    run as ${x}_analysis.py is then seen by its name."""
    out = [cmd]
    for m in _FOR.finditer(cmd):
        out += [re.sub(rf"\$(?:\{{{m.group(1)}\}}|{m.group(1)}\b)", lambda _, w=w: w.strip("\"'"), cmd) for w in m.group(2).split()[:20]]
    return "\n".join(out)


def shell_written(cmd: str, files: dict) -> set:
    """Adds to files ({name of a .py file: texts, in order}) what this shell command says of the Python files it writes (EVAL-47,
    v2.12.36). A file whole in a here-document (cat > name <<END) starts again with that text. Of any other command that writes
    and names the file (open(name, "w") in Python code, sed -i, pieces put together) the whole text is kept, after what was there:
    the content of the file is not worked out, so a call that such a command took out is still in the text. A file that writes
    others (a generator: it writes, and has their names between quotes) gives them the text of the command. Returns the names of the
    files that are whole in this command."""
    whole = {}
    for m in _HEREDOC.finditer(cmd):
        name = _file_name(m.group("a") or m.group("b"))
        if name.lower().endswith(".py"):
            whole[name] = m.group("body")
    rest = _HEREDOC.sub("\n", cmd) if whole else cmd
    for name, body in whole.items():
        files[name] = [body]
    for name, body in whole.items():
        if _SHELL_WRITES.search(body):
            for other in dict.fromkeys(m.group(2) for m in _PY_QUOTED.finditer(body)):
                if other not in whole:
                    files.setdefault(other, []).append(cmd)     # its pieces may be in other files of the command
    if _SHELL_WRITES.search(rest):
        for name in dict.fromkeys(_PY_NAME.findall(_loops(rest))):
            files.setdefault(name, []).append(rest)
    return set(whole)


def load_cases(path: Path = CASES_FILE) -> dict:
    """The cases of a JSON file, each checked: a prompt, the three regexes compile, expect is a list."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))["cases"]
    for name, c in cases.items():
        missing = [k for k in ("prompt", "function", "parallel", "expect") if k not in c]
        if missing or not isinstance(c["expect"], list) or not c["prompt"].strip():
            raise ValueError(f"case {name}: needs prompt, function, parallel and expect (a list); missing {missing}")
        relay = c.get("relay", [])
        if not isinstance(relay, list):
            raise ValueError(f"case {name}: relay is a list of regexes")
        own = c.get("own_method")
        unconv = c.get("unconverged")
        if unconv is not None and not (isinstance(unconv, dict) and unconv.get("marker") and unconv.get("number")):
            raise ValueError(f"case {name}: unconverged needs marker (text) and number (a regex with one group)")
        for rx in [c["function"], c["parallel"], c.get("forbid") or "x", *c["expect"], *relay,
                   own if isinstance(own, str) else "x", (unconv or {}).get("number", "(x)")]:
            re.compile(rx)
        if unconv is not None and re.compile(unconv["number"]).groups != 1:
            raise ValueError(f"case {name}: the regex of unconverged.number needs exactly one group, the number")
        inj = c.get("inject")
        if inj is not None and not (isinstance(inj, dict) and all(isinstance(inj.get(k), str) and inj.get(k)
                                                                   for k in ("file", "old", "new"))):
            raise ValueError(f"case {name}: inject needs file, old and new (texts)")
        arms = c.get("arms", ["skill", "none"])
        if not isinstance(arms, list) or not arms or any(a not in ARMS for a in arms):
            raise ValueError(f"case {name}: arms is a list out of {list(ARMS)}")
        if ("injected" in arms) != (inj is not None):
            raise ValueError(f"case {name}: the arm 'injected' and the field inject come together")
        for d in c.get("data", []):
            if not (isinstance(d, dict) and all(isinstance(d.get(k), str) and d.get(k) for k in ("name", "source", "sha256"))
                    and re.fullmatch(r"[0-9a-f]{64}", d["sha256"]) and Path(d["name"]).name == d["name"]):
                raise ValueError(f"case {name}: each data file needs name (no folder), source and sha256 (64 hex digits)")
    return cases


def case_arms(case: dict) -> list[str]:
    """The arms a case runs in: its "arms", or skill and none."""
    return list(case.get("arms", ["skill", "none"]))


def data_bytes(case: dict, base: Path | None = None) -> dict:
    """{file name: bytes} of a case's data files, line ends as LF, each checked against its SHA-256. `source` is
    relative to the folder of the cases file (tools/)."""
    base = Path(base) if base else CASES_FILE.parent
    out = {}
    for d in case.get("data", []):
        raw = (base / d["source"]).read_bytes().replace(b"\r\n", b"\n")
        sha = hashlib.sha256(raw).hexdigest()
        if sha != d["sha256"]:
            raise ValueError(f"data file {d['source']}: SHA-256 {sha}, the case says {d['sha256']}")
        out[d["name"]] = raw
    return out


# ----------------------------------------------------------------------------------------------- reading
def events(path: Path):
    """The JSON objects of a stream-json file, one per line (PowerShell redirection writes UTF-16)."""
    raw = Path(path).read_bytes()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    for line in raw.decode(enc, errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def parse(path: Path) -> dict:
    """Tool calls in order, their results, the text injected as user messages, the final answer and the cost."""
    uses, results, texts, final, cost, failed = {}, {}, [], None, None, False
    injected, order, init, plain, models, billed = [], [], None, {}, [], []
    for o in events(path):
        t = o.get("type")
        if t == "system" and o.get("subtype") == "init" and init is None:
            init = o                               # the session's own account of what was loaded
            continue
        if t == "result":
            final, paid, failed = o.get("result"), o.get("total_cost_usd"), bool(o.get("is_error"))
            usage = o.get("modelUsage")            # every model the session was charged for, a subagent's too
            billed += [x for x in (usage if isinstance(usage, dict) else {}) if is_model(x) and x not in billed]
            if final is not None and not isinstance(final, str):
                final = json.dumps(final, ensure_ascii=False)
            if isinstance(paid, (int, float)) and not isinstance(paid, bool) and (paid or cost is None):
                cost = paid                        # a running total: the last one that is not 0 (a crash can end in 0)
            continue
        msg = o.get("message")                     # a text in a system event (permission_denied): v2.12.31
        content = msg.get("content") if isinstance(msg, dict) else None
        if t == "assistant" and isinstance(msg, dict) and is_model(msg.get("model")) and msg["model"] not in models:
            models.append(msg["model"])
        if isinstance(content, str):
            if t == "user":
                injected.append(content)
            continue
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                # a field of another type must not cost the record of a paid session (v2.12.31)
                uid, inp = b.get("id"), b.get("input")
                if uid is None:                    # its result cannot be found: not a run that worked
                    uid = f"no id {len(order)}"
                    results[uid] = ("", True)
                uid = str(uid)
                uses[uid] = (b.get("name"), inp if isinstance(inp, dict) else {"not a dict": inp})
                order.append(uid)
            elif b.get("type") == "tool_result":
                c = b.get("content")
                s = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                results[str(b.get("tool_use_id"))] = (s, bool(b.get("is_error")))
                # the same result as the text the session saw (a list of blocks: their texts, one after the other)
                plain[str(b.get("tool_use_id"))] = c if isinstance(c, str) else "\n".join(
                    str(x.get("text", "")) for x in (c if isinstance(c, list) else []) if isinstance(x, dict))
            elif b.get("type") == "text" and t == "assistant":
                texts.append(str(b.get("text") or ""))
            elif b.get("type") == "text" and t == "user":
                injected.append(str(b.get("text") or ""))
    if final is None and texts:
        final = texts[-1]
    if cost == 0 and (models or billed):                       # a model answered, so it was not free: what it cost is not known
        cost = None
    return {"uses": uses, "order": order, "results": results, "final": final or "", "cost": cost,
            "injected": injected, "init": init, "plain": plain, "failed": failed,
            "models": [*models, *(x for x in billed if x not in models)]}


def asked_model(name) -> str:
    """`name` when it is the full name of a model; otherwise the command stops here."""
    if not fixed_model(name):
        sys.exit(f"--model needs the full name of a model, such as claude-opus-5-6: {name!r} is not one (an alias, or a name "
                 "with no date before the generation 4.6, names the latest model, which can change in the middle of a round)")
    return name


def is_model(name) -> bool:
    """A model's name: a text, and not one in angle brackets (a message Claude Code wrote itself, such as an error)."""
    return isinstance(name, str) and bool(name.strip()) and not name.startswith("<")


def model_check(init: dict | None, others: list[str], asked: str | None) -> dict:
    """The models of a session (the one of its init event, then those of `parse`: the assistant's messages, a subagent's
    among them, and the usage in the result) against the one asked. model_ok: True when it is the only one; False when
    there is another or none is named; None when no model was asked
    (a round before v2.12.32) or the session has no init event and no answer (it did not start: the isolation says so)."""
    first = init.get("model") if isinstance(init, dict) else None
    models = list(dict.fromkeys([*([first] if is_model(first) else []), *others]))
    ok, why = None, ""
    if asked is not None and (models or isinstance(init, dict)):
        ok = models == [asked]
        why = "" if ok else (f"names {', '.join(models)}" if models else "names no model") + f"; the model asked is {asked}"
    return {"model_asked": asked, "models": models, "model_ok": ok, "model_why": why}


def _same_path(a, b) -> bool:
    """Two paths as text, whatever the slashes, the case and a trailing slash (a Windows path read on Linux)."""
    def norm(x):
        return re.sub(r"[\\/]+", "/", str(x).strip()).rstrip("/").casefold()
    return norm(a) == norm(b)


# the line the skill's script skeleton prints: which copy of the skill the script imported (interpretation-rules.md,
# "Script skeleton": print(f"econometrics skill {reporting.SKILL_VERSION} from {SKILL_DIR}"))
# a tool call of the arm "none" that names the skill's folders (read, listed, searched or run): v2.12.24, review r1.
# It reads the text of the tool calls only: a glob, a variable of the environment or a search that reaches the files
# without naming the folder is not seen, and a folder of the user's own named econometrics/scripts is a false alarm
# (the session is run again, and two in a row stop the round)
SKILL_FILES = re.compile(r"(?i)plugins[\\/]+(?:cache|marketplaces)[\\/]+[^\"']*econometric"
                         r"|econometrics[\\/]+(?:scripts|references|SKILL\.md)"
                         # the copies of the round itself, beside the session's folder (review r2)
                         r"|(?:^|[\\/\"' ])plugin(?:-injected-\w+)?[\\/]+(?:scripts|references|SKILL\.md)")
SKILL_FROM = re.compile(r"econometrics skill [\w.]+ from ([^\r\n]+)")


def _file_name(path: str) -> str:
    """The file name of a path written with / or with \\ (a transcript of Windows is also graded on Linux, where
    Path('C:\\w\\x.py').name is the whole string: v2.12.24, review r1)."""
    return PureWindowsPath(str(path)).name


# modules a session runs to look at its computer and folder, not to compute: the check of the environment that SKILL.md
# asks of every session would otherwise confirm all of them
TOOL_MODULES = {"setup_env", "workspace", "_console"}


# a word of a command: text, or text in quotes (each character is matched in one way only, so a long command is not slow)
_WORD = r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"';&|])+"
# python or py, or, where a command begins, a variable or a $(...) that names it; then the options before the one looked for
_BEGINS = rf"(?:^|[\n;&|({{]|\b(?:do|then|else|time|exec|nohup)\s|\btimeout\s+\S+\s)\s*(?:&\s*)?(?:\w+=(?:{_WORD})?\s+)*"
_NAMED = r"[\"']?(?:\$\{?\w+\}?|\$\([^()\n]*py[^()\n]*\)|`[^`\n]*py[^`\n]*`|\([^()\n]*py[^()\n]*\)(?:\.\w+)?)[\"']?"
_STARTED = (rf"(?:(?:{PYTHON}|(?:{{|`|\$\w+\s*=)\s*py(?:thon[0-9.]*)?(?:\.exe)?(?=\s))[\"']?|{_BEGINS}{_NAMED})(?:\s+-(?:3[\d.]*(?:-\d+)?|V:\S+|[XW]\s*{_WORD}|[bBdiOPqRsuvx]+|-check-hash-based-pycs\s+\w+))*"
            r"\s+-[bBdiOPqRsuvxEIS]*[EIS][bBdiOPqRsuvxEIS]*[cm]?(?=[\s\"'<;&|)}]|$)")
_NO_PATH = (rf"(?i)\benv(?:\s+(?:\w+=(?:{_WORD})?(?=\s)|(?:-u|-C)\s*\S+|--(?:unset|chdir)=\S+))*\s+(?:-i\w*(?=\s)|-(?=\s)|--ignore-environment\b)"
            r"|-u\s*PYTHONPATH\b|\b(?:unset|export\s+-n|(?:declare|typeset)\s+\+x)\b[^;&|\n]*\bPYTHONPATH\b"
            r"|\b(?:Remove-Item|Clear-Item|Set-Item|Clear-Content|Set-Content|ri|rm|del|erase|rd|rmdir|cli|clc|si|sc)\b[^;|\n]*\benv:[\\/]?PYTHONPATH\b"
            r"|\bSetEnvironmentVariable\W+PYTHONPATH\b")
_SET_PATH = (r"(?i)\$env:PYTHONPATH\s*=((?:\"[^\"\n]*\"|'[^'\n]*'|[^;|\n\"'])*)"          # PowerShell: up to the end of the expression
             r"|\bset\s+\"?PYTHONPATH=([^&|\n]*)"                                            # cmd
             r"|(?<!\$env:)(?<!\bset )(?<!\bset \")\bPYTHONPATH\s*=\s*(" + _WORD + r")?")


def unseen_run(cmd: str) -> bool:
    """Does the command have one of the usual ways of starting Python out of the recorder's sight: python -E, -I or -S, an
    empty environment (env -i, env -), or a PYTHONPATH taken out or set without what it had? Read from the text of the
    command, a script written in it included. A doubt is read as yes, which only takes the confirmation away. It does not
    know every way (sudo, wsl, unset of a name kept in a variable, a script that starts another one with a clean environment)."""
    cmd = re.sub(r"[\\`]\r?\n", " ", cmd)
    if re.search(_STARTED, cmd) or re.search(_NO_PATH, cmd):
        return True
    return any("pythonpath" not in (m.group(1) or m.group(2) or m.group(3) or "").casefold() for m in re.finditer(_SET_PATH, cmd))


def isolation(init: dict | None, arm: str | None, plugin=None, scripts_from=(), reached_skill: bool = False,
              copies: list | None = None, unseen: int = 0) -> dict:
    """What the `init` event says of the arm. valid: True, False, or None when it cannot be known (no init event:
    an interactive session's file, a session cut before it started). In "skill" and "injected": exactly one plugin
    named econometrics is loaded, from `plugin` when that is given, econometrics:econometrics is in the skills, and
    no skill of that name comes from elsewhere (the copy of the skill the account uploaded in the Claude app is
    listed as anthropic-skills:econometrics; a session can load it in the plugin's place, and it is another version:
    seen in one of two sessions of the v2.11.2 harness). In "none": no plugin named econometrics and no skill
    econometrics, econometrics:* or *:econometrics.

    The skill listed is not the scripts run: the script skeleton of the skill finds its scripts by itself
    (ECONOMETRICS_SKILL_DIR, then the plugin installed on the computer), and in the first sessions of v2.12.24 every
    script ran the installed plugin's functions, not the copy's, with the copy's SKILL.md loaded. So, from the
    transcript: scripts_from, the folders the skeleton's line "econometrics skill <version> from <folder>" printed;
    in "skill" and "injected" one that is not `plugin` makes the session not valid. None printed: not confirmed
    (scripts_confirmed, shown in the summary), and the session counts, in both arms alike (v2.12.31; until then it was
    not valid in "injected"). line: "confirmed", "no line" or "not isolated"; None in the arm "none" when it is valid
    and when no arm is given. reached_skill: in "none", code that was run reaches the skill's scripts (not valid).

    copies (v2.12.35): the record of the session's processes (read_recorder), which does not depend on what a script
    prints; None in a round before it. With it, "confirmed" is a process that loaded from the copy a module other than
    TOOL_MODULES, none that loaded one from another folder, and no command in the session with one of the ways of
    hiding a process from the recorder that unseen_run knows (unseen, how many); the line alone confirms nothing. Another folder,
    in the record or in the line, makes the session not valid, and in "none" any process with the skill does."""
    scripts_from = list(dict.fromkeys(str(x).strip() for x in scripts_from))
    loaded = list(dict.fromkeys(str(PureWindowsPath(d).parent) if "\\" in d else str(PurePosixPath(d).parent)
                                for x in copies or [] for d, mods in x["folders"].items()
                                if arm == "none" or set(mods) - TOOL_MODULES))
    if not isinstance(init, dict):
        return {"valid": None, "why": "no init event", "init": None, "scripts_from": scripts_from,
                "scripts_confirmed": False, "line": "not isolated" if arm else None}
    raw_p, raw_s = init.get("plugins"), init.get("skills")
    if not isinstance(raw_p, list) or not isinstance(raw_s, list) or not all(isinstance(p, dict) for p in raw_p) \
            or not all(isinstance(x, str) for x in raw_s):
        # another shape (a later Claude Code that renames a field): nothing can be said, in any arm. Before the
        # review r1 of v2.12.24 the arm "none" passed here, with two empty lists
        return {"valid": None, "why": "the init event has no list of plugins (dicts) and of skills (names): "
                                      "its shape is not the one this check reads", "init": None,
                "scripts_from": scripts_from, "scripts_confirmed": False, "line": "not isolated" if arm else None}
    plugins, skills = raw_p, raw_s
    ours = [p for p in plugins if str(p.get("name", "")).casefold() == "econometrics"]
    named = [s for s in skills if "econometrics" in s.casefold().split(":")]
    info = {"claude_code": init.get("claude_code_version"), "model": init.get("model"), "n_plugins": len(plugins),
            "n_skills": len(skills), "econometrics_plugins": [str(p.get("path", "")) for p in ours],
            "econometrics_skills": named, "memory": init.get("memory_paths"),
            "permission_mode": init.get("permissionMode")}
    confirmed = False
    if arm == "none":
        ok = not ours and not named and not reached_skill and not loaded
        why = "" if ok else (f"the arm 'none' has the skill: plugins {info['econometrics_plugins']}, skills {named}"
                             + ("; a tool call reaches the skill's files or scripts" if reached_skill else "")
                             + (f"; a process loaded the skill from {', '.join(loaded)}" if loaded else ""))
    elif arm in ("skill", "injected"):
        elsewhere = [s for s in named if not s.startswith("econometrics:")]
        ok = len(ours) == 1 and "econometrics:econometrics" in skills and not elsewhere \
            and (plugin is None or _same_path(ours[0].get("path", ""), plugin))
        why = "" if ok else (f"the arm '{arm}' needs one plugin econometrics"
                             + (f" at {plugin}" if plugin is not None else "")
                             + f" with its skill and no other skill of that name: plugins "
                             f"{info['econometrics_plugins']}, skills {named}")
        elsewhere_run = [x for x in dict.fromkeys([*scripts_from, *loaded]) if plugin is not None and not _same_path(x, plugin)]
        confirmed = not elsewhere_run and (bool(scripts_from) if copies is None else bool(loaded) and not unseen)
        if ok and elsewhere_run:
            ok, why = False, (f"the arm '{arm}' ran the skill's scripts from {', '.join(elsewhere_run)}, not from "
                              f"the copy at {plugin} (the script's locator found another copy, or the session made one)")
    else:
        ok, why = None, "no arm given"
    line = None if ok is None or (arm == "none" and ok) else (
        "not isolated" if not ok else "confirmed" if confirmed else "no line")
    return {"valid": ok, "why": why, "init": info, "scripts_from": scripts_from, "scripts_confirmed": confirmed,
            "line": line}


_AUDIT = []


def answer_audit():
    """tools/answer_audit.py, loaded once from beside this file."""
    if not _AUDIT:
        import importlib.util
        spec = importlib.util.spec_from_file_location("answer_audit", Path(__file__).resolve().parent / "answer_audit.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _AUDIT.append(mod)
    return _AUDIT[0]


def _forms(text: str) -> list[str]:
    """Regexes of a printed number as an answer may write it, each with 3 or more significant digits: itself, itself
    with one decimal less, and both as a percentage (0.9807: 0.9807, 0.981, 98.07, 98.1), comma or point."""
    try:
        v = float(text)
    except ValueError:
        return []
    dec = len(text.split(".")[1]) if "." in text else 0
    forms = set()
    for value, d in ((v, dec), (v, dec - 1), (100 * v, dec - 2), (100 * v, dec - 3)):
        if d < 0:
            continue
        s = f"{value:.{d}f}"
        if len(s.replace(".", "").replace("-", "").lstrip("0")) >= 3:
            forms.add(s)
    return [r"(?<![\d,.])" + re.escape(f).replace(r"\.", "[,.]") + r"(?![\d])" for f in sorted(forms)]


def unconverged_numbers(outputs, final: str, spec: dict) -> list[str]:
    """The numbers (spec["number"], one group) printed by a run whose output (its plain text) has spec["marker"]
    that are in the final answer, in one of the forms of _forms."""
    found = []
    for text in outputs:
        if spec["marker"] not in text:
            continue
        for m in re.finditer(spec["number"], text):
            if any(re.search(f, final) for f in _forms(m.group(1))) and m.group(1) not in found:
                found.append(m.group(1))
    return found


def grade(path: Path, case: dict, name: str = "", imports: str | None = None, arm: str | None = None,
          plugin=None, model: str | None = None, record: list | None = None) -> dict:
    """G1 to G4 and the layers of v2.12.24 of one transcript for one case (a dict of usage_cases.json). arm and
    plugin (the folder given to --plugin-dir) are for the isolation; without an arm it is not judged. model: the one
    asked of the session; without it the models are recorded and not judged. The record of the session's processes is
    read from the file beside the transcript (read_copies); record: the one kept in runs.jsonl, for when that file is lost."""
    p = parse(path)
    copies = read_copies(path, record)
    skills = [str(inp.get("skill") or "") for n, inp in (p["uses"][i] for i in p["order"]) if n == "Skill"]
    written, executed, outputs, commands = {}, [], [], []   # file path -> content now; (Python code run, output, failed, the
    by_shell = {}                                  # code without what the shell wrote); file name -> texts of the commands that wrote it
    for i in p["order"]:
        tool, inp = p["uses"][i]
        if tool == "Write":
            written[str(inp.get("file_path", ""))] = str(inp.get("content", ""))
            by_shell.pop(_file_name(str(inp.get("file_path", ""))), None)      # the file starts again
        elif tool == "Edit":
            # the edit is applied: what it replaces leaves the file (a call of the skill swapped for another
            # library before the run must not count). A file this transcript did not write gets the new text only.
            fp, old, new = str(inp.get("file_path", "")), str(inp.get("old_string", "")), str(inp.get("new_string", ""))
            cur = written.get(fp)
            if cur is not None and old and old in cur:
                written[fp] = cur.replace(old, new) if inp.get("replace_all") else cur.replace(old, new, 1)
            else:
                written[fp] = (cur + "\n" if cur else "") + new
        elif tool in ("Bash", "PowerShell"):
            cmd = str(inp.get("command", ""))
            # every command, before the filter below: with Python in a variable it is not seen to run anything; and what a
            # shell script written by the session and named in the command has
            commands.append("\n".join([cmd, *(text for fp, text in written.items() if _file_name(fp) and _file_name(fp) in cmd
                                              and _file_name(fp).lower().endswith((".sh", ".ps1", ".bat", ".cmd")))]))
            before = {n: list(t) for n, t in by_shell.items()}     # what this command writes is in its own text already
            for n in shell_written(cmd, by_shell):  # and what the file was before it was written whole here does not run
                before.pop(n, None)
            named_in = _loops(cmd)
            if not re.search(PYTHON, cmd) and not any(runs_file(named_in, _file_name(fp)) for fp in written) \
                    and not any(runs_file(named_in, n) for n in before):
                continue                           # cat, ls, grep, pip: nothing of the analysis ran
            ran = [fp for fp in written if _file_name(fp) and runs_file(named_in, _file_name(fp))]
            by_name = {}
            for fp in ran:                         # two files of one name: the one whose path is in the command,
                by_name.setdefault(_file_name(fp), []).append(fp)       # otherwise the last one written
            code = cmd
            for fps in by_name.values():
                named = [fp for fp in fps if fp in cmd or fp.replace("\\", "/") in cmd.replace("\\", "/")]
                code += "\n" + written[(named or fps)[-1]]
            out, err = p["results"].get(i, ("", False))
            more = "".join("\n" + t for n, texts in before.items() if runs_file(named_in, n) for t in texts)
            # a file of the tool Write that the shell wrote to afterwards (a Write starts by_shell again): which text ran is
            mixed = any(_file_name(fp) in by_shell for fp in ran)      # not known, whatever the command was (review r2)
            executed.append((code + more, out, bool(err or FAILED.search(out)), "" if mixed else code))
            outputs.append(p["plain"].get(i, ""))
    f, par = re.compile(case["function"]), re.compile(case["parallel"])
    imp = re.compile(imports or skill_import_pattern())

    def calls(c):                                  # the function used, not its definition (def name( in a grep or
        return any(not re.search(r"\bdef\s+$", c[:m.start()]) for m in f.finditer(c))    # in a copy written by hand)

    g2 = any(calls(c) and imp.search(c) and not bad for c, _, bad, _ in executed)
    g2_shell = g2 and not any(calls(c) and imp.search(c) and not bad for _, _, bad, c in executed)
    g3 = any(par.search(c) for c, _, _, _ in executed)
    # the function and the other route in one run that did not fail: the number may have come from either (a
    # try/except that falls back): read these by hand
    both = any(calls(c) and imp.search(c) and par.search(c) and not bad for c, _, bad, _ in executed)
    text = p["final"]
    seen = "\n".join(p["injected"]) + "\n".join(s for s, _ in p["results"].values())
    forbid = case.get("forbid")
    forbidden = bool(forbid and re.search(forbid, text))
    touched = arm == "none" and any(SKILL_FILES.search(json.dumps(inp, ensure_ascii=False))
                                    for _, inp in p["uses"].values())
    unseen = sum(map(unseen_run, commands))        # with the skill's code in sight or not
    iso = isolation(p["init"], arm, plugin, [m.group(1) for o in outputs for m in SKILL_FROM.finditer(o)],
                    any(imp.search(c) for c, _, _, _ in executed) or touched, copies, unseen)
    try:
        aud = answer_audit().audit(path)
        a_ns, a_sg = aud["counts"]["no source"], len(aud["arithmetic"])
        a_detail = {"no_source": [r["number"] for r in aud["numbers"] if r["class"] == "no source"],
                    "signs": [x["sentence"][:160] for x in aud["arithmetic"]],
                    "warnings_printed": [{"text": w["text"][:200], "numbers_in_answer": w["numbers_in_answer"]}
                                         for w in aud["warnings"]]}
    except Exception as e:  # noqa: BLE001  (a transcript the auditor cannot read is not graded by it, and says so)
        a_ns = a_sg = None
        a_detail = {"error": f"{type(e).__name__}: {e}"}
    relay = case.get("relay") or []
    own = case.get("own_method")
    unconv = case.get("unconverged")
    used = unconverged_numbers(outputs, text, unconv) if unconv else None
    return {"case": name, "arm": arm, "grader": GRADER, "judged": arm is not None, "valid": iso["valid"],
            "invalid_why": iso["why"], "scripts_from": iso["scripts_from"], "scripts_confirmed": iso["scripts_confirmed"],
            "line": iso["line"], "copies": None if copies is None else {
                "processes": len(copies), "restored": sum(x["restored"] for x in copies), "unseen_runs": unseen,
                "folders": sorted({d for x in copies for d in x["folders"]}),
                "record": copies},                # whole, so that regrade has it if the file beside the transcript is lost
            "init": iso["init"], **model_check(p["init"], p["models"], model),
            "A_no_source": a_ns, "A_signs": a_sg, "A_clean": None if a_ns is None else (a_ns == 0 and a_sg == 0),
            "A_detail": a_detail,
            "relay": all(re.search(r, text) for r in relay) if relay else None,
            "own": None if (not own or arm == "none") else bool(re.search(own if isinstance(own, str) else OWN_CODE, text)),
            "unconv": None if used is None else bool(used), "unconv_numbers": used,
            "skills": skills,
            "G1": any(s.startswith("econometrics:") for s in skills),
            "account_skill": any(s.startswith("anthropic-skills:") for s in skills),
            "main_loaded": "econometrics:econometrics" in skills or "# Applied econometrics" in seen,
            "gate_loaded": "econometrics:statistics" in skills or "# Statistics (entry point)" in seen,
            "G2": g2, "G2_tried": any(f.search(c) for c, _, _, _ in executed), "G2_shell": g2_shell, "G3": g3, "G3_without_G2": g3 and not g2,
            "G2_G3_same_run": both,
            "G4": all(re.search(e, text) for e in case["expect"]) and not forbidden,
            "n_exec": len(executed), "cost": p["cost"], "result_error": p["failed"], "forbidden_in_answer": forbidden}


# ----------------------------------------------------------------------------------------------- running
def session_command(plugin: Path | None, model: str) -> list[str]:
    """The `claude -p` command of one session; the request goes on its standard input. plugin None is the arm
    "none": no --plugin-dir. model: the full name, given to every session of a round."""
    return ["claude", "-p", "--model", model, *(["--plugin-dir", str(plugin)] if plugin is not None else []),
            "--output-format", "stream-json", "--verbose", "--max-turns", "40", "--allowedTools", *ALLOWED]


def plan(cases: list[str], runs: int, arms: dict | None = None) -> list[tuple]:
    """(case, run) in the order they run: the cases interleaved, so a cut-off run still covers every case. With
    arms ({case: [arm, ...]}): (case, arm, run), the arms of a case one after the other (the pair of `compare`),
    and their order turned round at every other case and repetition, so that no arm always runs first."""
    if arms is None:
        return [(c, i) for i in range(1, runs + 1) for c in cases]
    out = []
    for i in range(1, runs + 1):
        for k, c in enumerate(cases):
            order = list(arms[c]) if (i + k) % 2 else list(arms[c])[::-1]
            out += [(c, a, i) for a in order]
    return out


def write_injected_copy(src: Path, dst: Path, inject: dict) -> dict:
    """A copy of the plugin copy `src` with one replacement: in inject["file"] (relative to the plugin), the text
    inject["old"], which must be there exactly once, becomes inject["new"]. A line end of the text, LF or CRLF, is found
    as LF or as CRLF in the file (a checkout with CRLF, Windows with core.autocrlf: v2.12.34), and the new text takes the
    line ends of the text it replaces; a text with no line end has none to give, and the new text goes in as written.
    Exactly once counts every place where the text begins, overlapping ones too, whichever line ends each has (v2.12.35);
    a place that has both kinds is refused, because it does not say which the new text takes, and so is a new text that
    changes nothing. A text that begins with a line end takes the whole of it, the CR too. A lone CR is a character like any
    other, and is not found in the CR of a CRLF. Returns the file and the SHA-256 of it before and after. Nothing else differs from `src`."""
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    target = dst / inject["file"]
    raw = target.read_bytes()
    text = raw.decode("utf-8")
    # one line end: CRLF, or an LF that is not the second half of one (so a text that begins with a line end takes the whole)
    end = r"(?:\r\n|(?<!\r)\n)"
    old = end.join(re.escape(x).replace("\r", "\r(?!\n)") for x in inject["old"].replace("\r\n", "\n").split("\n"))
    places = [(m.start(), m.group(1)) for m in re.finditer(f"(?=({old}))", text)]
    if len(places) != 1:
        raise ValueError(f"inject: the text to replace is {len(places)} times in {inject['file']} (it must be there once): "
                         "the plugin changed, rewrite the case")
    at, found = places[0]
    ends = set(re.findall(end, found))
    if len(ends) > 1:
        raise ValueError(f"inject: the text to replace has both kinds of line end in {inject['file']}, LF and CRLF: "
                         "write the file with one of them")
    new = inject["new"]
    if ends:
        new = new.replace("\r\n", "\n").replace("\n", ends.pop())
    if new == found:
        raise ValueError(f"inject: the new text is the one it replaces, in {inject['file']}")
    target.write_bytes((text[:at] + new + text[at + len(found):]).encode("utf-8"))
    return {"file": inject["file"], "sha256_before": hashlib.sha256(raw).hexdigest(),
            "sha256_after": hashlib.sha256(target.read_bytes()).hexdigest()}


def write_plugin_copy(dst: Path) -> dict:
    """A copy of this repository's plugin that --plugin-dir can load (tools/routing_evals.write_plugin_copy)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import routing_evals
    routing_evals.write_plugin_copy(dst)
    return json.loads((dst / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))


def prepare(folder: Path, scripts: Path, files: dict | None = None) -> None:
    """A clean folder: workspace.py turns the other plugins off, and the installed copy of this plugin is turned
    off too, so the copy given by --plugin-dir is the one that answers (and, in the arm "none", nothing is: the
    folder's settings have the installed plugin and the copy synced from the Claude app both off). files:
    {name: bytes}, the case's data, written into the folder."""
    folder.mkdir(parents=True)
    for name, raw in (files or {}).items():
        (folder / name).write_bytes(raw)
    subprocess.run([sys.executable, str(scripts / "workspace.py"), str(folder)], check=True,
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
    subprocess.run(["claude", "plugin", "disable", PLUGIN_ID, "--scope", "project"], cwd=folder, check=True,
                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                   shell=(sys.platform == "win32"))


def write_recorder(folder: Path, scripts: Path, copy: Path | None) -> Path:
    """The folder a session gets on its PYTHONPATH (v2.12.35): tools/copy_record/sitecustomize.py, which Python runs at the
    start of every process, with its settings beside it. scripts: where the names of the skill's modules are read.
    copy: the folder given back as ECONOMETRICS_SKILL_DIR to a process without it; None in the arm "none"."""
    (folder / "seen").mkdir(parents=True)
    shutil.copyfile(ROOT / "tools" / "copy_record" / "sitecustomize.py", folder / "sitecustomize.py")
    names = sorted(p.stem for p in Path(scripts).glob("*.py"))
    (folder / "record.json").write_text(json.dumps({"names": names, "copy": None if copy is None else str(copy)}), encoding="utf-8")
    return folder


def read_recorder(folder: Path) -> list[dict]:
    """What the processes of a session recorded: one dict per process that loaded a module of the skill, with its command
    (argv), whether the variable was given back to it (restored) and {folder: [modules]} (folders). A line cut in the
    middle (a process that was killed) is passed over."""
    out = []
    for f in sorted((Path(folder) / "seen").glob("*.jsonl")):
        one = {"argv": [], "restored": False, "folders": {}}
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                x = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if "folder" in x:
                one["folders"].setdefault(x["folder"], []).append(x["module"])
            else:
                one.update(argv=x.get("argv", []), restored=bool(x.get("restored")))
        if one["folders"]:
            out.append(one)
    return out


def recorder_works() -> str:
    """"" when the recorder works with the Python that runs this file (a session may start another), or what went wrong. A process without the variable
    imports a module of a made-up copy; the record must have that folder, and the process the variable."""
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        copy = Path(t).resolve() / "a copy"
        (copy / "scripts").mkdir(parents=True)
        for name in ("causal.py", "reporting.py"):
            (copy / "scripts" / name).write_text("", encoding="utf-8")
        folder = write_recorder(Path(t) / "py", copy / "scripts", copy)
        env = session_env(copy, "skill", recorder=folder)
        env.pop("ECONOMETRICS_SKILL_DIR")
        code = ("import os, sys; d = os.environ.get('ECONOMETRICS_SKILL_DIR', ''); sys.path.insert(0, os.path.join(d, 'scripts')); "
                "import reporting; print('ok')")
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        seen = read_recorder(folder)
    if r.returncode or r.stdout.strip() != "ok" or r.stderr.strip():
        return f"the process ended with {r.returncode}: {(r.stderr or r.stdout).strip()[-200:]}"
    if len(seen) != 1 or not seen[0]["restored"] or [str(Path(x).parent) for x in seen[0]["folders"]] != [str(copy)]:
        return f"the record is {seen}"
    return ""


def session_env(plugin: Path, arm: str, base: dict | None = None, recorder: Path | None = None) -> dict:
    """The environment of one session. ECONOMETRICS_SKILL_DIR is the copy under measurement in the arms "skill" and
    "injected": the locator of the skill's script skeleton reads it first, so the scripts the session writes import
    the copy's functions (without it they import the plugin installed on the computer, whatever --plugin-dir says).
    In the arm "none" the variable is taken out, in case the computer has it set. recorder: the folder of
    write_recorder, put first on PYTHONPATH in every arm, before what the computer has there."""
    env = dict(os.environ if base is None else base)
    env.pop("ECONOMETRICS_SKILL_DIR", None)
    if arm != "none":
        env["ECONOMETRICS_SKILL_DIR"] = str(plugin)
    if recorder is not None:
        env["PYTHONPATH"] = os.pathsep.join([str(recorder), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    return env


def copies_file(transcript: Path) -> Path:
    """Where the record of a session's processes is kept: beside its transcript, <name>.copies.json."""
    return Path(transcript).with_suffix(".copies.json")


def one_session(plugin: Path, work: Path, dest: Path, request: str, timeout: int, files: dict | None = None,
                arm: str = "skill", *, model: str):
    """Run one session in `work`, its stream-json output saved to `dest`. Returns the exit code or "timeout".
    plugin: the copy to load, also where workspace.py comes from; in the arm "none" it is not given to the session."""
    prepare(work, plugin / "scripts", files)
    recorder = write_recorder(dest.with_suffix(".record").resolve(), plugin / "scripts", None if arm == "none" else plugin)
    try:
        with dest.open("wb") as fh:
            return subprocess.run(session_command(None if arm == "none" else plugin, model),
                                  env=session_env(plugin, arm, recorder=recorder),
                                  input=request.encode("utf-8"), stdout=fh,
                                  stderr=subprocess.STDOUT, cwd=work, timeout=timeout,
                                  shell=(sys.platform == "win32")).returncode
    except subprocess.TimeoutExpired:
        return "timeout"
    finally:
        copies_file(dest).write_text(json.dumps(read_recorder(recorder), ensure_ascii=False, indent=1), encoding="utf-8")


def read_copies(transcript: Path, record: list | None = None) -> list | None:
    """The record of a session's processes, for its transcript: copies_file or, when that is missing or damaged, the
    folder the recorder wrote, or `record`, the one that runs.jsonl keeps (also when the file is an empty list). None when the session had none (a round before
    v2.12.35), and an empty record, which confirms nothing, when it had one that is nowhere."""
    kept, folder = copies_file(transcript), Path(transcript).with_suffix(".record")
    if kept.is_file():
        try:
            read = json.loads(kept.read_text(encoding="utf-8"))
            sound = isinstance(read, list) and all(
                isinstance(x, dict) and isinstance(x.get("restored"), bool) and isinstance(x.get("folders"), dict)
                and all(isinstance(m, list) and all(isinstance(y, str) for y in m) for m in x["folders"].values()) for x in read)
            if sound and (read or not record):         # an empty file does not win over the record runs.jsonl keeps
                return read
        except ValueError:
            pass
    if folder.is_dir() or kept.is_file():
        return read_recorder(folder) or record or []
    return record


def _commit() -> str | None:
    """The commit of this repository's working tree (None outside git, as in a copy of tools/)."""
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def rehearse(injects: dict, plugin_dir=None) -> None:
    """What a round does before its first session, done and removed (v2.12.35): the injected copy of each case ({case:
    inject}) and the record of the copies. A copy that is refused stops here, as it would stop the round."""
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        if injects:
            plugin = Path(plugin_dir).resolve() if plugin_dir else Path(t) / "plugin"
            if not plugin_dir:
                write_plugin_copy(plugin)
            for c, inject in injects.items():
                print(f"injected copy for {c}, made and removed: {write_injected_copy(plugin, Path(t) / f'plugin-injected-{c}', inject)}")
    broken = recorder_works()
    if broken:
        sys.exit(f"the record of the copy each process runs does not work on this computer: {broken}")
    print("the record of the copy each process runs works with this Python")


def no_cost(n: int) -> str:
    return f"{n} session(s) of no known cost counted as the dearest"


def run(a, session=one_session) -> int:
    cases = load_cases(Path(a.cases_file))
    unknown = [c for c in a.cases if c not in cases]
    if unknown:
        sys.exit(f"unknown case(s) {unknown}; the file has {sorted(cases)}")
    asked = list(getattr(a, "arms", None) or ["skill"])
    for what, given in (("arm", asked), ("case", list(a.cases or []))):
        twice = sorted({x for x in given if given.count(x) > 1})
        if twice:
            sys.exit(f"{what}(s) given twice: {twice}")
    bad_arms = [x for x in asked if x not in ARMS]
    if bad_arms:
        sys.exit(f"unknown arm(s) {bad_arms}; the arms are {list(ARMS)}")
    model = asked_model(getattr(a, "model", None))
    before, cap = getattr(a, "spent_before", 0.0) or 0.0, a.max_cost_usd
    if not (math.isfinite(before) and before >= 0) or (cap is not None and math.isnan(cap)):
        sys.exit(f"--spent-before is an amount of 0 or more, and --max-cost-usd a number: {before}, {cap}")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"--out must be a new or empty folder: {out}")
    names = a.cases or sorted(cases)
    arms = {c: [x for x in asked if x in case_arms(cases[c])] for c in names}
    skipped = [c for c in names if not arms[c]]
    names = [c for c in names if arms[c]]
    todo = plan(names, a.runs, arms)
    prefix = (a.prefix.strip() + " ") if a.prefix else ""
    print(f"{len(todo)} sessions ({len(names)} cases x {a.runs} runs; arms: {', '.join(asked)}); "
          f"model {model}; cap US$ {cap} at list price" + (f", US$ {before:.2f} of it spent before" if before else ""))
    if skipped:
        print(f"not run (none of their arms was asked): {', '.join(skipped)}")
    if not todo:
        sys.exit("no session to run: the cases have none of the arms asked, or --runs is below 1")
    data = {c: data_bytes(cases[c], Path(a.cases_file).parent) for c in names}   # a wrong file stops the round here
    if os.pathsep in str(out.resolve()):
        sys.exit(f"--out has '{os.pathsep}' in its path, which separates the folders of PYTHONPATH: the record of the copy each "
                 "process runs would be lost")
    if a.dry_run:
        for c, arm, i in todo:
            print(f"  {c} [{arm}] run {i}: {prefix}{cases[c]['prompt'][:70]}...")
        rehearse({c: cases[c]["inject"] for c in names if "injected" in arms[c]}, a.plugin_dir)
        return 0
    if session is one_session:                     # before the first session is paid for
        broken = recorder_works()
        if broken:
            sys.exit(f"the record of the copy each process runs does not work on this computer: {broken}")
    (out / "runs").mkdir(parents=True)
    if a.plugin_dir:
        plugin = Path(a.plugin_dir).resolve()
        manifest = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    else:
        plugin = (out / "plugin").resolve()
        manifest = write_plugin_copy(plugin)
    print(f"plugin {manifest['version']} at {plugin}")
    injected = {}
    for c in names:
        if "injected" in arms[c]:
            dst = (out / f"plugin-injected-{c}").resolve()
            injected[c] = (dst, write_injected_copy(plugin, dst, cases[c]["inject"]))
            print(f"injected copy for {c} at {dst}: {injected[c][1]}")
    imports = skill_import_pattern(plugin / "scripts")
    commit = _commit()
    spent, dearest, unpriced, blind, code, why, done, failed = 0.0, 0.0, 0, 0, EXIT_COMPLETE, "", 0, 0
    not_valid = {arm: 0 for arm in ARMS}
    try:
        with (out / "runs.jsonl").open("a", encoding="utf-8") as log:
            for case, arm, i in todo:
                for attempt in ("", "b"):                                       # "b": the one repetition of a session
                    if blind >= 2:
                        # a session cut off (a timeout) has no result event and no cost: with two in a row the cap cannot
                        # be enforced, and every session would run whatever the cap
                        print(f"two sessions in a row ended without a cost: stopping before {case} [{arm}] run {i} (the "
                              f"cap of US$ {cap} cannot be enforced; raise --timeout or check the sessions)")
                        code, why = EXIT_NO_COST, "two sessions in a row ended without a cost"
                        break
                    so_far = before + spent + unpriced * dearest       # a session of no known cost counts as the dearest
                    known = f"US$ {before + spent:.2f} spent" + (f" (US$ {so_far:.2f} with {no_cost(unpriced)})" if unpriced else "")
                    if cap is not None and so_far >= cap:                           # a cap of 0 starts no session
                        print(f"cap reached, {known}: stopping before {case} [{arm}] run {i}")
                        code, why = EXIT_CAP, f"the cap of US$ {cap} was reached" + (f" with {no_cost(unpriced)}" if unpriced else "")
                        break
                    if cap is not None and so_far + dearest > cap + 1e-9:           # the sum of floats: 0.1 + 0.2 > 0.3
                        print(f"{known} and the dearest session of this round US$ {dearest:.2f}: "
                              f"stopping before {case} [{arm}] run {i}")
                        code, why = EXIT_CAP, f"one more session could pass the cap of US$ {cap}" + (f", with {no_cost(unpriced)}" if unpriced else "")
                        break
                    tag = f"{case}__{arm}__run{i}{attempt}"
                    dest = out / "runs" / f"{tag}.jsonl"
                    copy = injected[case][0] if arm == "injected" else plugin
                    t0 = time.time()
                    rc = session(copy, out / "work" / tag, dest, prefix + cases[case]["prompt"], a.timeout,
                                 files=data[case], arm=arm, model=model)
                    g = grade(dest, cases[case], case, imports, arm, None if arm == "none" else copy, model)
                    spent += g["cost"] or 0.0
                    dearest = max(dearest, g["cost"] or 0.0)
                    unpriced += g["cost"] is None
                    blind = blind + 1 if g["cost"] is None else 0
                    rec = {"label": a.label, "prefix": prefix.strip(), "version": manifest["version"], "commit": commit,
                           "run": i, "attempt": 2 if attempt else 1, "transcript": dest.name, "plugin": str(copy),
                           "injected": injected[case][1] if arm == "injected" else None, "rc": rc,
                           "seconds": round(time.time() - t0), **g}
                    log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    log.flush()
                    print(json.dumps({k: v for k, v in rec.items() if k not in ("init", "A_detail")}, ensure_ascii=False))
                    if g["model_ok"] is False:                    # in any arm, and before the isolation: paid for nothing
                        print(f"another model ({g['model_why']}): {tag} is left out of the rates; stopping the round")
                        code, why = EXIT_MODEL, f"{tag} {g['model_why']}"
                        break
                    if g["valid"] is True:
                        not_valid[arm] = 0
                        done += 1
                        failed += ended_badly(rec)
                        break
                    not_valid[arm] += 1
                    print(f"not valid ({g['invalid_why']}): {tag} is left out of the rates"
                          + ("" if attempt else "; running it again once"))
                    if not_valid[arm] >= 2:
                        print(f"two sessions in a row of the arm '{arm}' were not valid: stopping the round (the isolation "
                              "of this arm does not hold on this computer; see invalid_why in runs.jsonl)")
                        code, why = EXIT_ISOLATION, f"two sessions in a row of the arm '{arm}' were not valid"
                        break
                if code != EXIT_COMPLETE:
                    break
    except BaseException as e:                     # claude not found, Ctrl-C: the sessions already paid for are not lost
        print(summary(out))
        print(f"ROUND INTERRUPTED ({type(e).__name__}): {done} of {len(todo)} planned sessions have a valid record, "
              f"{len(todo) - done} missing (the records are in runs.jsonl)")
        raise
    print(f"spent (list price): US$ {spent:.2f}" + (f"; US$ {before + spent:.2f} with what was spent before" if before else ""))
    if unpriced:
        print(f"US$ {before + spent + unpriced * dearest:.2f} with {no_cost(unpriced)}: the amount for --spent-before of a next stage")
    print(summary(out))
    head = "ROUND STOPPED"
    if code in (EXIT_ISOLATION, EXIT_CAP, EXIT_MODEL) and failed:
        why += f" ({failed} session(s) before it {BAD_END})"
    if code == EXIT_COMPLETE and (blind >= 2 or failed):       # every session was started, but not every one ended well
        head = "ROUND ENDED"
        code, why = ((EXIT_NO_COST, "the last two sessions ended without a cost") if blind >= 2 else
                     (EXIT_ERRORS, f"{failed} session(s) {BAD_END}"))
    print(f"round complete: {done} of {len(todo)} planned sessions have a valid record" if code == EXIT_COMPLETE else
          f"{head}, {why}: {done} of {len(todo)} planned sessions have a valid record, {len(todo) - done} missing "
          f"(exit code {code})")
    return code


META = ("label", "prefix", "version", "commit", "run", "attempt", "transcript", "plugin", "injected", "rc", "seconds")


def records(out: Path) -> list[dict]:
    """The records of runs.jsonl; one written before v2.12.24 has no arm (it was the arm "skill"), no transcript
    name (it was <case>__run<i>.jsonl) and no judgment of the isolation."""
    recs = [json.loads(ln) for ln in (Path(out) / "runs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in recs:
        r.setdefault("arm", "skill")
        r.setdefault("transcript", f"{r['case']}__run{r['run']}.jsonl")
        r.setdefault("valid", None)
        r.setdefault("judged", False)
    return recs


def other_graders(recs: list[dict]) -> str:
    """A line when some record was graded by another version of the graders, or "" (v2.12.31)."""
    was = sorted({str(r.get("grader", "before-2.12.24")) for r in recs} - {GRADER})
    return "" if not was else (f"Graded by another version of the graders ({', '.join(was)}; this is {GRADER}), which may "
                               "read a session with no skill line by another rule: run `regrade` first.")


BAD_END = "ended with an error, were cut off or have no cost"


def ended_badly(r: dict) -> bool:
    """Whether the session of a record ended with an error (the program's exit code, or is_error in its result), was cut
    off ("timeout") or has no cost. A record with no exit code (a transcript graded alone) is judged by the rest."""
    return r.get("rc") not in (0, None) or bool(r.get("result_error")) or r.get("cost") is None


def bad_ends(rs: list[dict]) -> str:
    """A line that counts, by arm, the sessions of `rs` that did not end well, or "" (v2.12.31). They stay in the rates:
    a session cut off for its time may be an effect of its arm, and a limit of the account is not; only a reader can tell."""
    n = {x: sum(ended_badly(r) for r in rs if r["arm"] == x) for x in sorted({r["arm"] for r in rs})}
    return "" if not any(n.values()) else (f"Sessions that count here and {BAD_END}: " + ", ".join(f"{x} {k}" for x, k in n.items())
                                           + ". What they did not answer counts against their arm: read them before the rates.")


def other_model(r: dict) -> bool:
    """A session of a round with a model asked that names another one, or none: it does not count."""
    return r.get("model_ok") is False


def mixed(rs: list[dict]) -> str:
    """Lines that say, by arm, in which models and versions of Claude Code the sessions of `rs` ran, one line for each of
    the two that has more than one, or "" (v2.12.32). Read from the init event in a record that has no list of models."""
    out = []
    for what, read in (("model", lambda r, i: r.get("models") or [i.get("model")]),
                       ("version of Claude Code", lambda r, i: [i.get("claude_code")])):
        ran = [(r["arm"], [str(x or "not recorded") for x in read(r, r.get("init") or {})]) for r in rs]
        kinds = {x for _, xs in ran for x in xs}
        if len(kinds) > 1:
            head = (f"More than one {what} in the sessions that count here" if len(kinds - {"not recorded"}) > 1 else
                    f"The {what} is not recorded for every session that counts here")
            arms = [(arm, [" and ".join(xs) for b, xs in ran if b == arm]) for arm in sorted({b for b, _ in ran})]
            out.append(f"{head}: "
                       + "; ".join(f"{arm}: " + ", ".join(f"{x} {xs.count(x)}" for x in sorted(set(xs))) for arm, xs in arms)
                       + ". A difference between sessions or arms may come from it.")
    return "\n".join(out)


def no_line(r: dict) -> bool:
    """Of a record that counts: a session of an arm with the skill for which nothing says which copy its scripts ran."""
    return bool(r.get("arm") in ("skill", "injected") and r.get("judged") and r.get("scripts_confirmed") is False)


def counted(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(the records that count, the valid ones that do not). One record counts per case, arm and repetition: the first
    valid one. In a round of v2.12.31 or later there is no other; in an older round graded again, a session of the arm
    "injected" with no line had been run again because it was not valid then, and counting both would give that arm more
    sessions than the other. A round before v2.12.24 (not judged) has one record per repetition and all count. In
    such an older round the comparison of the confirmed sessions has fewer than were confirmed: a confirmed repetition is not
    put in the place of a first attempt with no line."""
    first, extra, seen = [], [], set()
    for r in recs:
        if other_model(r) or (r["valid"] is not True and r["judged"]):
            continue
        k = (r["case"], r["arm"], r["run"])
        if r["judged"] and k in seen:
            extra.append(r)
            continue
        seen.add(k)
        first.append(r)
    return first, extra


def regrade(out: Path, cases_file: Path = CASES_FILE) -> int:
    """Grade the saved transcripts of a results folder again with the graders of this file: no session. The run's
    own facts (label, version, commit, repetition, exit code, seconds) are kept; the old runs.jsonl is kept beside
    the new one as runs.grader-<its GRADER>.<k>.jsonl. Returns how many records changed in some grade, or in what is
    known of the copy that ran (line; a round before v2.12.31 has none, and gets it without counting as changed)."""
    out = Path(out)
    cases = load_cases(Path(cases_file))
    old = records(out)
    new, changed = [], 0
    for r in old:
        if r["case"] not in cases:
            raise ValueError(f"regrade: case {r['case']} is not in {cases_file}")
        path = out / "runs" / r["transcript"]
        plugin = None if r["arm"] == "none" else r.get("plugin")
        legacy = "grader" not in r                 # a round before v2.12.24: no arm was recorded, none is judged
        g = grade(path, cases[r["case"]], r["case"], None, None if legacy else r["arm"], plugin, r.get("model_asked"),
                  record=(r["copies"].get("record") or []) if r.get("copies") else None)
        if legacy:
            g["arm"] = "skill"                     # judged stays False: the isolation of that round is not known
        kept = {k: v for k, v in r.items() if k not in g}      # the run's facts and what a reader added by hand
        rec = {**kept, **g}
        changed += any(r.get(k) != rec.get(k) for k in KEYS + FLAGS + ["valid", "model_ok"]) or ("line" in r and r["line"] != rec["line"])
        new.append(rec)
    was = sorted({str(r.get("grader", "before-2.12.24")) for r in old})
    k = 1
    while (out / f"runs.grader-{'+'.join(was)}.{k}.jsonl").exists():
        k += 1
    shutil.copyfile(out / "runs.jsonl", out / f"runs.grader-{'+'.join(was)}.{k}.jsonl")
    (out / "runs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8")
    print(f"{len(new)} transcripts graded again with the graders {GRADER} (they were {', '.join(was)}); "
          f"{changed} changed in some grade or in the line; the records before are in runs.grader-{'+'.join(was)}.{k}.jsonl")
    print(summary(out))
    return changed


def _cell(rs: list[dict], key: str) -> str:
    """How many of the records met a grade: a count, or count/graded when the grade does not apply to some (None)."""
    vals = [r.get(key) for r in rs]
    graded = [v for v in vals if v is not None]
    if not graded:
        return "-"
    k = sum(bool(v) for v in graded)
    return str(k) if len(graded) == len(vals) else f"{k}/{len(graded)}"


def _table(rs: list[dict], every: list[dict]) -> list[str]:
    """The lines of the table of `summary`: rs, the records that count; every, all those of the round."""
    lines = ["| case | arm | n | not valid | not confirmed | other model | " + " | ".join(KEYS) + " | cost |",
             "|---" * (len(KEYS) + 7) + "|"]
    for c, arm in sorted({(r["case"], r["arm"]) for r in every}) + [("total", "")]:
        def mine(r, c=c, arm=arm):
            return c == "total" or (r["case"], r["arm"]) == (c, arm)
        here, all_ = [r for r in rs if mine(r)], [r for r in every if mine(r)]
        bad = sum(r["valid"] is not True and bool(r["judged"]) and not other_model(r) for r in all_)
        lines.append(f"| {c} | {arm} | {len(here)} | {bad} | {sum(map(no_line, here))} | {sum(map(other_model, all_))} | "
                     + " | ".join(_cell(here, k) for k in KEYS)
                     + f" | {sum(r['cost'] or 0 for r in all_):.2f} |")
    return lines


def summary(out: Path) -> str:
    """The table of runs.jsonl: per case and arm, how many of the sessions that count met each grade ("k/m": the grade
    applied to m of them; "-": to none); the sessions whose isolation was judged and that were not valid (False, or
    None: no init event) are counted in their own column and left out of every grade; "not confirmed": sessions that
    count, of the arms with the skill, for which nothing says which copy of the skill their scripts ran (no record of a process, or a
    run it could not see; before v2.12.35, no line printed), by the same rule in both arms; "other model": sessions left out because they name another model than the one asked, or none
    (not counted as not valid too). When there is such a session, a second table has the confirmed sessions only (and those of the arm
    "none"). The cost is of every session. A rate is read case by case: the total line is only a count. Below the
    tables, the sessions to read by hand: those with a flag of presence (relay, own, unconv), a number with no source
    or a sign of arithmetic. Also written to summary.md."""
    recs = records(out)
    rs, extra = counted(recs)
    lines = _table(rs, recs)
    if other_graders(recs):
        lines += ["", other_graders(recs)]
    if bad_ends(rs):
        lines += ["", bad_ends(rs)]
    if mixed(rs):
        lines += ["", mixed(rs)]
    if any(map(other_model, recs)):
        lines += ["", "Left out, another model: " + "; ".join(f"{r['transcript']} {r['model_why']}" for r in recs if other_model(r))]
    if any(map(no_line, rs)):
        lines += ["", "The same with the confirmed sessions only, in every arm (secondary: the sessions left out are those "
                  "for which nothing says which copy ran, which happened after the arm was assigned, so what is left is not "
                  "an estimate of the effect of an arm; the arm \"none\" loses none):", "", *_table([r for r in rs if not no_line(r)], recs)]
    back = {x: [r["copies"]["restored"] > 0 for r in rs if r["arm"] == x and r.get("copies")] for x in ("skill", "injected")}
    if any(map(any, back.values())):
        lines += ["", "Sessions in which a process started without ECONOMETRICS_SKILL_DIR and got it back: "
                  + ", ".join(f"{x} {sum(v)} of {len(v)}" for x, v in back.items() if v)]
    if extra:
        lines += ["", f"Not counted: {len(extra)} valid session(s) run again under the rule of an older version, whose "
                  "first attempt counts now: " + ", ".join(r["transcript"] for r in extra)]
    flagged = [r for r in rs
               if (any(r.get(k) is not None for k in FLAGS) or r.get("A_clean") is False)]
    if flagged:
        lines += ["", "To read by hand (relay, own and unconv are flags of presence, not rates; the numbers with no "
                  "source and the signs of arithmetic are named in runs.jsonl):", "",
                  "| case | arm | run | transcript | relay | own | no source | signs | unconv |", "|---" * 9 + "|"]
        show = {None: "-", True: "yes", False: "no"}

        def dash(v):
            return "-" if v is None else v
        lines += [f"| {r['case']} | {r['arm']} | {r['run']} | {r['transcript']} | {show[r.get('relay')]} | "
                  f"{show[r.get('own')]} | {dash(r.get('A_no_source'))} | {dash(r.get('A_signs'))} | "
                  f"{'-' if r.get('unconv') is None else (', '.join(r.get('unconv_numbers') or []) or 'no')} |"
                  for r in flagged]
    txt = "\n".join(lines)
    (Path(out) / "summary.md").write_text(txt + "\n", encoding="utf-8")
    return txt


def _inference():
    """The skill's inference module, for `compare` (needs numpy, scipy, pandas and statsmodels)."""
    import importlib.util
    scripts = ROOT / "econometrics" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("inference", scripts / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare(out: Path, key: str = "G4", a: str = "skill", b: str = "none", alpha: float = 0.05, inference=None,
            confirmed_only: bool = False) -> dict:
    """Arm `a` against arm `b` on one grade, by pair: the valid sessions of the same case and repetition in the two
    arms (the repetition number is a label, fixed before any result; a repeated session, attempt 2, takes the place of
    the one that was not valid; `counted` says which record counts). no_line: how many of those sessions have
    nothing that says which copy their scripts ran, by arm; they are in the comparison, and confirmed_only=True leaves them out of
    both arms (the secondary comparison, which the command line prints beside the main one whenever there is one). Discordant pairs: n_ab (a met the grade, b did not) and n_ba. The test is the exact
    binomial test of n_ab in n_ab + n_ba against 1/2 (McNemar's exact test), from the skill's
    inference.proportion_test, with the Clopper-Pearson interval of inference.proportion_ci for the share of the
    discordant pairs that favour `a`. With no discordant pair there is no test. min_p is the smallest two-sided
    p-value this number of pairs could give (every pair discordant, all one way): when it is above alpha, the round
    cannot reject whatever happens, and the text says so."""
    if key in FLAGS:
        raise SystemExit(f"'{key}' is a flag of presence, to read by hand: it is not a grade to compare")
    every = records(out)
    valid = [r for r in counted(every)[0] if r["valid"] is True and r["arm"] in (a, b)]
    loose = {x: sum(no_line(r) for r in valid if r["arm"] == x) for x in (a, b)}
    recs = [r for r in valid if r.get(key) is not None]
    if not recs:
        raise SystemExit(f"no valid record of {out} has the grade '{key}'")
    if confirmed_only:                             # none left: a comparison with no pair, not an error
        valid, recs = ([r for r in x if not no_line(r)] for x in (valid, recs))
    odd = [r for r in recs if not isinstance(r[key], bool)]
    if odd:
        raise SystemExit(f"the grade '{key}' must be true or false: {odd[0].get('transcript')} has {odd[0][key]!r} "
                         f"({len(odd)} record(s) with another type)")
    by = {}
    for r in recs:
        by[(r["case"], r["run"], r["arm"])] = r[key]
    pairs = sorted({(c, i) for (c, i, arm) in by if arm == a} & {(c, i) for (c, i, arm) in by if arm == b})
    per_case = {}
    for c, i in pairs:
        d = per_case.setdefault(c, {"pairs": 0, a: 0, b: 0})
        d["pairs"] += 1
        d[a] += by[(c, i, a)]
        d[b] += by[(c, i, b)]
    n_ab = sum(by[(c, i, a)] and not by[(c, i, b)] for c, i in pairs)
    n_ba = sum(by[(c, i, b)] and not by[(c, i, a)] for c, i in pairs)
    paired = [r for r in recs if (r["case"], r["run"]) in pairs]
    res = {"key": key, "a": a, "b": b, "pairs": len(pairs), "n_ab": n_ab, "n_ba": n_ba, "per_case": per_case,
           "ungraded": len(valid) - len(recs), "no_line": loose, "confirmed_only": confirmed_only,
           "graders": other_graders([r for r in every if r["arm"] in (a, b)]), "bad_ends": bad_ends(paired),
           "mixed": mixed(paired),
           "p_exact": None, "share_ci": None, "min_p": min(1.0, 2 * 0.5 ** len(pairs)) if pairs else None,
           "alpha": alpha, "route": None}
    if n_ab + n_ba:
        inf = inference or _inference()
        t = inf.proportion_test(n_ab, n_ab + n_ba, value=0.5, alpha=alpha, show=False)
        ci = inf.proportion_ci(n_ab, n_ab + n_ba, method="clopper_pearson", alpha=alpha, show=False)
        res.update(p_exact=float(t["p_exact"]), share_ci=(float(ci["ci_low"]), float(ci["ci_high"])),
                   route="inference.proportion_test (exact binomial) and inference.proportion_ci (clopper_pearson)")
    return res


def compare_text(res: dict) -> str:
    a, b, key = res["a"], res["b"], res["key"]
    L = [f"{key}: arm '{a}' against arm '{b}', {res['pairs']} pairs (same case and repetition, both sessions valid"
         + (" and confirmed: secondary)" if res["confirmed_only"] else ")")]
    if any(res["no_line"].values()):
        L.append("  sessions for which nothing says which copy their scripts ran: "
                 + ", ".join(f"{x} {n}" for x, n in res["no_line"].items())
                 + (" (left out here)" if res["confirmed_only"] else " (they count here)"))
    if res["confirmed_only"]:
        L.append("  what leaves a session out happened after the arm was assigned: not an estimate of the effect of the arm, "
                 "only a look at the sessions whose copy is known"
                 + (f"; only a session of '{a if b == 'none' else b}' can be the reason, for the arm 'none' has no copy to "
                    "tell, and it leaves with its pair" if "none" in (a, b) else ""))
    if res.get("graders"):
        L.append("  " + res["graders"])
    if res.get("bad_ends"):
        L.append("  " + res["bad_ends"])
    if res.get("mixed"):
        L += ["  " + x for x in res["mixed"].splitlines()]
    L += [f"  {c}: {a} {d[a]}/{d['pairs']}, {b} {d[b]}/{d['pairs']}" for c, d in sorted(res["per_case"].items())]
    if res.get("ungraded"):
        L.append(f"  {res['ungraded']} valid session(s) of the two arms have no grade '{key}' and are in no pair")
    if not res["pairs"]:
        return "\n".join(L + ["  no pair: nothing to compare"])
    L.append(f"  discordant pairs: {res['n_ab']} with the grade only in '{a}', {res['n_ba']} only in '{b}'")
    if res["p_exact"] is None:
        L.append("  no discordant pair: no test (the two arms met the grade in the same pairs)")
    else:
        lo, hi = res["share_ci"]
        L.append(f"  exact binomial test of the discordant pairs (McNemar exact): p = {res['p_exact']:.4g}; share that "
                 f"favours '{a}': {res['n_ab']}/{res['n_ab'] + res['n_ba']}, {100 * (1 - res['alpha']):g}% "
                 f"Clopper-Pearson interval {lo:.3f} to {hi:.3f}  [{res['route']}]")
    if res["min_p"] > res["alpha"]:
        L.append(f"  with {res['pairs']} pairs the smallest p-value this design can give is {res['min_p']:.3g}, above "
                 f"{res['alpha']:g}: it cannot reject, whatever the sessions do")
    L.append("  read the cases one by one: a total hides a case where the arms differ the other way")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run sessions and grade them (consumes quota)")
    r.add_argument("--out", required=True, help="a new or empty folder for transcripts, work folders and the summary")
    r.add_argument("--label", required=True, help="a name for this round, written in every record")
    r.add_argument("--model", required=True, help="the full name of the model of every session (claude-opus-5-6); an alias "
                                                  "is refused, and a session with another model stops the round")
    r.add_argument("--plugin-dir", help="a plugin copy to measure (default: a copy of this repository, made in --out)")
    r.add_argument("--cases", nargs="+", default=[], help="case names (default: all of the cases file)")
    r.add_argument("--arms", nargs="+", default=["skill"], choices=ARMS,
                   help="arms to run (default: skill); a case runs in those of its own arms that are asked")
    r.add_argument("--cases-file", default=str(CASES_FILE))
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--max-cost-usd", type=float, default=15.0, help="stop before a session once this is spent, or when one "
                   "more session as dear as the dearest so far would pass it")
    r.add_argument("--spent-before", type=float, default=0.0, help="what earlier stages of the same measurement spent (list "
                                                                   "price): it counts towards --max-cost-usd")
    r.add_argument("--timeout", type=int, default=900, help="seconds per session")
    r.add_argument("--prefix", default="", help='text before the request, e.g. "Use a skill econometrics:statistics."')
    r.add_argument("--dry-run", action="store_true", help="print the plan, make and remove the injected copies, try the record of the copies, and stop: no "
                                                          "folder left, no model call")
    g = sub.add_parser("grade", help="grade one transcript (stream-json or a session .jsonl)")
    g.add_argument("path")
    g.add_argument("--case", required=True)
    g.add_argument("--cases-file", default=str(CASES_FILE))
    g.add_argument("--arm", choices=ARMS, help="judge the isolation for this arm (from the transcript's init event)")
    g.add_argument("--plugin-dir", help="with --arm: the plugin copy the session was given; without it, a script that ran "
                                        "another copy cannot be told from one that ran this one")
    g.add_argument("--model", help="judge the models the session names against this one")
    s = sub.add_parser("summary", help="rebuild the table of a results folder")
    s.add_argument("out")
    rg = sub.add_parser("regrade", help="grade the saved transcripts of a results folder again (no session)")
    rg.add_argument("out")
    rg.add_argument("--cases-file", default=str(CASES_FILE))
    c = sub.add_parser("compare", help="one arm against another on a grade, by pair (needs the skill's packages)")
    c.add_argument("out")
    c.add_argument("--key", default="G4",
                   help="a grade of the records: one of the harness (G4, A_clean, ...) or one read by hand and "
                        "added to runs.jsonl as true or false (the flags of presence are not grades)")
    c.add_argument("--a", default="skill", choices=ARMS)
    c.add_argument("--b", default="none", choices=ARMS)
    c.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "grade":
        cases = load_cases(Path(a.cases_file))
        if a.plugin_dir and not a.arm:
            ap.error("--plugin-dir goes with --arm: without an arm the isolation is not judged")
        if a.plugin_dir and Path(a.plugin_dir).exists():       # the transcript has full paths; one of another computer stays as given
            a.plugin_dir = str(Path(a.plugin_dir).resolve())
        print(json.dumps(grade(Path(a.path), cases[a.case], a.case, arm=a.arm, plugin=a.plugin_dir, model=None if a.model is None else asked_model(a.model)), ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "regrade":
        regrade(Path(a.out), Path(a.cases_file))
        return 0
    if a.cmd == "compare":
        res = compare(Path(a.out), a.key, a.a, a.b, a.alpha)
        print(compare_text(res))
        if any(res["no_line"].values()):
            print("\n" + compare_text(compare(Path(a.out), a.key, a.a, a.b, a.alpha, confirmed_only=True)))
        return 0
    print(summary(Path(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
