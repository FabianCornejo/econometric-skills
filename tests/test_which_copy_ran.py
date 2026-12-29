"""
tools/usage_evals.py: which copy of the skill the scripts of a session ran (v2.12.35).

In the measurement of v2.12.34 the harness counted 12 valid sessions of 12 and had confirmed the copy in none; in 7 a script
had run the plugin installed on the computer. In all 7 the session had taken ECONOMETRICS_SKILL_DIR out to run its script
as the user would. The record tested here does not read the screen: Python processes are started for real, with the
environment of a session, a made-up copy under measurement and a made-up plugin installed in a made-up home folder.

  1. the recorder (tools/copy_record/sitecustomize.py): one case for each way of starting a script;
  2. the commands the recorder cannot see, read from their text;
  3. the verdict: confirmed, no line, not valid, in each arm, with the record and without it;
  4. one_session, regrade, the summary and the test of the recorder before a round;
  5. --dry-run makes the injected copies, and the text they replace must be there exactly once.

Run from the repository root:  python3 tests/test_which_copy_ran.py
Needs: the standard library. No `claude` is called.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
spec = importlib.util.spec_from_file_location("usage_evals", ROOT / "tools" / "usage_evals.py")
ue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ue)

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except (Exception, SystemExit) as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    if isinstance(cond, tuple):
        cond, info = cond
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else str(info)[:1500])


def attempt(fn, default=None):
    try:
        return fn()
    except (Exception, SystemExit) as e:  # noqa: BLE001
        print(f"(raised {type(e).__name__}: {str(e)[:200]})")
        return default


# ------------------------------------------------------------------------------------------------- 1. the recorder
tmp = Path(tempfile.mkdtemp()).resolve() / "Fabian Cornejo"       # a folder with a space, as on one of the computers
HOME = tmp / "home"
COPY = tmp / "round 1" / "plugin"
MARKET = HOME / ".claude" / "plugins" / "marketplaces" / "econometric-skills" / "econometrics"
for where, version_ in ((COPY, "9.9.9"), (MARKET, "1.1.1")):
    (where / "scripts").mkdir(parents=True)
    for name, text in (("causal.py", ""), ("reporting.py", f"SKILL_VERSION = '{version_}'\n"), ("inference.py", ""), ("_console.py", ""),
                       ("setup_env.py", "import _console\nprint('doctor')\n")):
        (where / "scripts" / name).write_text(text, encoding="utf-8")
WORK = tmp / "work"
WORK.mkdir()
rules = (ROOT / "econometrics" / "references" / "interpretation-rules.md").read_text(encoding="utf-8")
SKELETON = [x for x in re.findall(r"```python\n(.*?)```", rules, re.S) if "def _skill_dir" in x][0]
LINE = [x for x in SKELETON.splitlines() if x.startswith("print(")][0]
# the skeleton as it is, with the line that says which copy ran taken out: nothing on the screen tells
(WORK / "analise.py").write_text(SKELETON.replace(LINE, "print('versao', reporting.SKILL_VERSION)"), encoding="utf-8")
n_rec = [0]


def recorder(copy=COPY):
    n_rec[0] += 1
    return ue.write_recorder(tmp / "rec" / str(n_rec[0]), COPY / "scripts", copy)


def base_env(**kw):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ECONOMETRICS_SKILL_DIR")}
    return {**env, "HOME": str(HOME), "USERPROFILE": str(HOME), "PYTHONIOENCODING": "utf-8", **kw}


def run(args, rec, drop=False, arm="skill", cwd=WORK, set_to=None, **kw):
    """One Python process with the environment of a session. drop: without the variable, as after `unset`."""
    env = ue.session_env(COPY, arm, base_env(**kw), rec)
    if drop:
        env.pop("ECONOMETRICS_SKILL_DIR", None)
    if set_to is not None:
        env["ECONOMETRICS_SKILL_DIR"] = str(set_to)
    r = subprocess.run([sys.executable, *args], env=env, cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=120)
    return r, ue.read_recorder(rec)


def folders(seen):
    return sorted({d for x in seen for d in x["folders"]})


def one(seen):
    """The first record, or one that says nothing: a check that finds none fails, and does not stop the file."""
    return seen[0] if seen else {"argv": [""], "restored": None, "folders": {}}


IN_COPY, IN_MARKET = [str(COPY / "scripts")], [str(MARKET / "scripts")]
r, seen = run(["analise.py"], recorder())
check("a script with the skill's skeleton and no line on the screen: the record has the copy's folder, the modules the script "
      "imports (reporting and causal) and its command; the variable was there, so nothing was given back",
      r.returncode == 0 and r.stdout.strip() == "versao 9.9.9" and r.stderr == "" and folders(seen) == IN_COPY and len(seen) == 1
      and sorted(one(seen)["folders"].get(IN_COPY[0], [])) == ["causal", "reporting"] and one(seen)["restored"] is False
      and one(seen)["argv"][-1] == "analise.py", (r, seen))
r, seen = run(["analise.py"], recorder(), drop=True)
check("the same script without ECONOMETRICS_SKILL_DIR (a session that runs it as the user would): the process gets the "
      "variable back and runs the copy, not the installed plugin, and the record says that it was given back",
      r.stdout.strip() == "versao 9.9.9" and r.stderr == "" and folders(seen) == IN_COPY and [x["restored"] for x in seen] == [True], (r, seen))
r, seen = run(["analise.py"], recorder(None), drop=True)
check("  ... and with nothing to give back (the setting of the arm none) it runs the installed plugin, which the record shows: "
      "this is what happened in the 7 sessions of v2.12.34",
      r.stdout.strip() == "versao 1.1.1" and folders(seen) == IN_MARKET and [x["restored"] for x in seen] == [False], (r, seen))
r, seen = run(["analise.py"], recorder(), set_to=MARKET)
check("a variable set to another copy is left as it is, and the record has that copy's folder",
      r.stdout.strip() == "versao 1.1.1" and folders(seen) == IN_MARKET and one(seen)["restored"] is False, (r, seen))
r, seen = run(["analise.py"], recorder(), set_to="")
check("  ... and one set to nothing is given back, as one that is not there", r.stdout.strip() == "versao 9.9.9" and folders(seen) == IN_COPY
      and one(seen)["restored"] is True, (r, seen))
r0, seen0 = run(["-c", "import os; print(repr(os.environ.get('ECONOMETRICS_SKILL_DIR')))"], recorder(), drop=True)
check("a process that does not load the skill leaves no record, and it gets the variable all the same",
      r0.stdout.strip() == repr(str(COPY)) and seen0 == [], (r0, seen0))
blind = {}
for flag in ("-E", "-I", "-S"):
    blind[flag] = run([flag, "analise.py"], recorder(), drop=True)
check("python -E, -I and -S are not seen: no record, and the script runs the installed plugin (the limit the texts say)",
      all(x.stdout.strip() == "versao 1.1.1" and s == [] for x, s in blind.values()), blind)
rec = recorder()
env = ue.session_env(COPY, "skill", base_env(), rec)
many = [subprocess.Popen([sys.executable, "analise.py"], env=env, cwd=WORK, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for _ in range(6)]
errs = [p.communicate(timeout=120)[1] for p in many]
seen = ue.read_recorder(rec)
check("six processes at the same time: six records, each whole", errs == [b""] * 6 and len(seen) == 6
      and all(sorted(x["folders"].get(IN_COPY[0], [])) == ["causal", "reporting"] for x in seen), (errs, seen))
other = tmp / "do usuario"
other.mkdir()
(other / "meu_modulo.py").write_text("X = 7\n", encoding="utf-8")
(other / "sitecustomize.py").write_text("import os\nos.environ['DO_USUARIO'] = 'sim'\n", encoding="utf-8")
r, seen = run(["-c", "import os, sys, meu_modulo; sys.path.insert(0, os.environ['ECONOMETRICS_SKILL_DIR'] + '/scripts'); import reporting; "
               "print(meu_modulo.X, os.environ.get('DO_USUARIO'))"], recorder(), PYTHONPATH=str(other))
check("a PYTHONPATH the computer already has is kept after the recorder's folder: its modules are found, and a "
      "sitecustomize there still runs", r.stdout.strip() == "7 sim" and r.stderr == "" and folders(seen) == IN_COPY, (r, seen))
HEAD = "import os, sys; sys.path.insert(0, os.environ['ECONOMETRICS_SKILL_DIR'] + '/scripts'); import reporting; "
ends = {k: run(["-c", HEAD + v], recorder()) for k, v in {"error": "raise ValueError('x')", "exit": "sys.exit(3)", "killed": "os._exit(4)"}.items()}
check("a script that ends in an error, in sys.exit or in os._exit (no end of process to write at) has its record, and keeps "
      "its exit code", [ends[k][0].returncode for k in ("error", "exit", "killed")] == [1, 3, 4]
      and all(folders(s) == IN_COPY for _, s in ends.values()), ends)
r, seen = run(["-c", "import os, subprocess, sys; os.environ.pop('ECONOMETRICS_SKILL_DIR'); sys.exit(subprocess.run([sys.executable, 'analise.py']).returncode)"], recorder())
check("a script started by another script, which took the variable out: recorded, from the copy, given back",
      r.stdout.strip() == "versao 9.9.9" and folders(seen) == IN_COPY and [x["restored"] for x in seen] == [True], (r, seen))
(WORK / "risk.py").write_text("Y = 1\n", encoding="utf-8")
(WORK / "inference.py").write_text("Y = 1\n", encoding="utf-8")
r, seen = run(["-c", "import risk, inference; print(risk.Y)"], recorder())
check("a module of the session's own, or of PyPI, with the name of one of the skill's (inference, risk) is not the skill: no record",
      r.stdout.strip() == "1" and seen == [], (r, seen))
(WORK / "inference.py").unlink()
r, seen = run([str(COPY / "scripts" / "setup_env.py"), "--doctor"], recorder())
r2, seen2 = run(["-c", f"import importlib.util as u; s = u.spec_from_file_location('m', r'{MARKET / 'scripts' / 'inference.py'}'); m = u.module_from_spec(s); "
                 "s.loader.exec_module(m); import sys; sys.modules['m'] = m"], recorder())
check("a file of the skill run directly (the check of the environment) and one loaded by its path are recorded when the process "
      "ends, with the module's name", r.stdout.strip() == "doctor" and folders(seen) == IN_COPY
      and sorted(one(seen)["folders"].get(IN_COPY[0], [])) == ["_console", "setup_env"] and folders(seen2) == IN_MARKET, (r, seen, r2, seen2))
broken = {}
for k in ("no settings", "settings cut", "no folder to write"):
    rec = recorder()
    if k == "no settings":
        (rec / "record.json").unlink()
    elif k == "settings cut":
        (rec / "record.json").write_text("{", encoding="utf-8")
    else:
        shutil.rmtree(rec / "seen")
    broken[k] = run(["analise.py"], rec)
check("a recorder that fails says nothing and stops nothing (3 ways of failing): the script's output is its own, with no "
      "error; there is no record", all(x.returncode == 0 and x.stdout.strip() == "versao 9.9.9" and x.stderr == "" and s == []
                                       for x, s in broken.values()), broken)
r, seen = run(["-c", "import os; os.chdir('..'); exec(open(os.path.join('work', 'analise.py'), encoding='utf-8').read())"], recorder())
moved_run = run([os.path.relpath(COPY / "scripts" / "setup_env.py", WORK)], recorder())
(COPY / "scripts" / "sai.py").write_text("import os\nos.chdir(os.sep)\n", encoding="utf-8")
moved_2 = run([os.path.relpath(COPY / "scripts" / "sai.py", WORK)], recorder())
(COPY / "scripts" / "sai.py").unlink()
check("a script that changes its folder is recorded, and so is a file of the skill started by a relative path, also when the folder is "
      "another at the end", folders(seen) == IN_COPY and all(
          x.returncode == 0 and m in one(y)["folders"].get(IN_COPY[0], []) for m, (x, y) in {"setup_env": moved_run, "sai": moved_2}.items()), (r, seen, moved_run, moved_2))
for name, only in (("so_causal", "causal.py"), ("so_reporting", "reporting.py")):
    (tmp / name).mkdir()
    (tmp / name / only).write_text("", encoding="utf-8")
half = [run(["-c", f"import sys; sys.path.insert(0, r'{tmp / n}'); import {m}"], recorder()) for n, m in (("so_causal", "causal"), ("so_reporting", "reporting"))]
check("a folder with a causal.py and no reporting.py, or the reverse, is not the skill", all(x.returncode == 0 and s == [] for x, s in half), half)
gone = tmp / "gone"
gone.mkdir()
r, seen = run(["-c", f"import os, shutil, subprocess, sys; os.chdir(r'{tmp}'); os.chdir('gone'); os.rmdir(r'{gone}'); "
               f"sys.exit(subprocess.run([sys.executable, r'{WORK / 'analise.py'}']).returncode)"], recorder()) if os.name != "nt" else (None, None)
if r is not None:                                 # Windows does not remove the current folder of a process
    check("a process that starts in a folder that was removed is recorded all the same", r.returncode == 0 and folders(seen) == IN_COPY, (r, seen))
two = recorder(), recorder()
r, seen = run(["analise.py"], two[0], PYTHONPATH=str(two[1]), drop=True)
check("two recorders on the PYTHONPATH (a session inside another): one record in each, and they do not start each other without end",
      r.returncode == 0 and r.stderr == "" and [len(list((x / "seen").glob("*"))) for x in two] == [1, 1], (r, [len(list((x / "seen").glob("*"))) for x in two]))
(other / "sitecustomize.py").write_text("print('do computador')\nvalor = 7  # of another size than the next one: Python's cache goes by size and second\n", encoding="utf-8")
r = [run(["-c", "import sitecustomize; print(sitecustomize.valor)"], a, PYTHONPATH=os.pathsep.join(map(str, b)))[0]
     for a, b in ((recorder(), [other]), (recorder(), [recorder(), other]))]
check("the computer's own sitecustomize runs once and is the module a script gets by that name, with one recorder on the path or two",
      [(x.returncode, x.stdout.split(), x.stderr) for x in r] == [(0, ["do", "computador", "7"], "")] * 2, r)
(other / "sitecustomize.py").write_text("raise RuntimeError('do usuario')\n", encoding="utf-8")
env = base_env(PYTHONPATH=str(other))
plain = subprocess.run([sys.executable, "-c", "print(1)"], env=env, cwd=WORK, capture_output=True, text=True, encoding="utf-8")
r, _ = run(["-c", "print(1)"], recorder(), PYTHONPATH=str(other))
check("an error in the computer's own sitecustomize shows on the screen as it does without the recorder",
      "do usuario" in plain.stderr and (r.returncode, r.stdout, r.stderr) == (plain.returncode, plain.stdout, plain.stderr), (r, plain))
link = tmp / "atalho"
try:
    link.symlink_to(COPY, target_is_directory=True)
except OSError:
    link = None
if link:                                          # Windows makes links only with a permission the CI may not have
    r, seen = run(["analise.py"], recorder(), set_to=link)
    check("a copy reached by a link is recorded by its real folder", folders(seen) == IN_COPY, (r, seen))
else:
    print("SKIP a copy reached by a link: this computer does not let a link be made")
rec = recorder()
(rec / "seen" / "2-2.jsonl").write_text('{"argv": ["y"], "restored": true}\n', encoding="utf-8")
(rec / "seen" / "1-1.jsonl").write_text('{"argv": ["x"], "restored": true}\n{"folder": "/a/scripts", "module": "causal"}\n{"folder": "/a/scr', encoding="utf-8")
check("a record cut in the middle of a line keeps the lines before it",
      lambda: (ue.read_recorder(rec) == [{"argv": ["x"], "restored": True, "folders": {"/a/scripts": ["causal"]}}], ue.read_recorder(rec)))

# ------------------------------------------------------------------------------ 2. the runs the recorder cannot see
S = "$S/econometrics/scripts"
HIDDEN = ["python -E a.py", "py -3.13 -I a.py", "python3 -X utf8 -S a.py", "python -W ignore -bE a.py", "cd x && py -uE a.py",
          "env -i python a.py", "env -u PYTHONPATH python a.py", "unset ECONOMETRICS_SKILL_DIR PYTHONPATH; python a.py",
          f'PYTHONPATH="{S}" python a.py', f"export PYTHONPATH={S}; python a.py", "$env:PYTHONPATH = 'C:\\s'; py a.py",
          "Remove-Item Env:\\PYTHONPATH; py a.py", "PYTHONPATH= python a.py", "env --ignore-environment python a.py",
          '& "C:\\Program Files\\Python313\\python.exe" -I a.py', '"$PY" -E a.py', "$PY -I a.py", "py -V:3.13 -E a.py", "python -Im pytest",
          'python -Ec "import x"', "python \\\n  -E a.py", "py `\r\n -E a.py", "python --check-hash-based-pycs never -E a.py", "env - python a.py",
          "env HOME=/x -i python a.py", 'env HOME="/a b" PATH=$PATH -i python a.py', "env -u ECONOMETRICS_SKILL_DIR -u PYTHONPATH py a.py",
          "export -n PYTHONPATH; python a.py", "$env:PYTHONPATH=$null; py a.py", "ri env:PYTHONPATH; py a.py", "rm Env:PYTHONPATH; py a.py",
          "Clear-Item Env:PYTHONPATH; py a.py", "[Environment]::SetEnvironmentVariable('PYTHONPATH',$null); py a.py", "set PYTHONPATH=&& python a.py",
          'PY=$(which python3); "$PY" -I a.py', "PY=python3; $PY -E a.py", '"$(which python3)" -I a.py', "`which python3` -I a.py", "timeout 60 ${PY} -I a.py", "r=`python3 -I a.py`; echo $r",
          "A=1 $PY -I a.py", "& (Get-Command python).Source -I a.py", "if($x){python -I a.py}", "$out=python -I a.py", "python3 -I<<E\nx\nE",
          'python -W "ignore:a b" -I a.py', "python -Xutf8 -I a.py", "env -C /x -i python a.py", "env -u X -i python a.py", "env --unset=X -i python a.py",
          "env X='a b' -i python a.py", "env --unset=PYTHONPATH python a.py", "declare +x PYTHONPATH; python a.py", "unset -v A B PYTHONPATH; python a.py",
          'set "PYTHONPATH=" && python a.py', '$env:PYTHONPATH="C:\\x;" + "y"; py a.py']
PLAIN = ["python a.py", "py -3.13 a.py", "py -3.13 -X utf8 a.py", "python -u a.py", "unset ECONOMETRICS_SKILL_DIR; py -3.14 a.py",
         "env -u ECONOMETRICS_SKILL_DIR py -3.14 a.py", "PYTHONIOENCODING=utf-8 python a.py", f'PYTHONPATH="{S}:$PYTHONPATH" python a.py',
         '$env:PYTHONPATH = "C:\\s;$env:PYTHONPATH"; py a.py', "python a.py -E", "python a.py | grep -E 'x|y'",
         "python -c \"print(1)\" -I", "py a.py | sed -E 's/a/b/'", "python -m pip list -I", "Get-ChildItem $d -Include *.py; py a.py", "echo $env:PYTHONPATH; py a.py", 'PYTHONPATH+=":/x" python a.py',
         "env HOME=/x python a.py", "python -W ignore a.py", "python -X importtime a.py", "git log --author=python -S foo; python a.py",
         "for f in $x; do python $f -v; done", "test $n -eq 1 && python a.py",
         'curl "$URL" -sS -o d.csv; python a.py', 'grep "$pat" -E a.txt; python a.py', 'awk -v x="$n" -E f; python a.py', "Get-ChildItem Env:PYTHONPATH; py a.py",
         "Test-Path Env:PYTHONPATH; py a.py", "(Get-Item Env:PYTHONPATH).Value; py a.py", '$env:PYTHONPATH="C:\\x;" + $env:PYTHONPATH; py a.py',
         "set PYTHONPATH=C:\\x;%PYTHONPATH% && py a.py", "rm a.txt; echo $env:PYTHONPATH; py a.py",
         "& $cmd -Include *.py; py a.py"]
check(f"a command that hides its Python from the recorder is known by its text ({len(HIDDEN)} of {len(HIDDEN)}): the flags E, I and S, alone or "
      "with others, with Python by its path, in quotes, in a variable or in $(...); an empty environment; PYTHONPATH taken out or set without what it had",
      [x for x in HIDDEN if not ue.unseen_run(x)] == [], [x for x in HIDDEN if not ue.unseen_run(x)])
check(f"  ... and {len(PLAIN)} that do not are not taken for one: ECONOMETRICS_SKILL_DIR taken out, PYTHONPATH with what it had or only looked at, the same "
      "letters after the script, in -c, in grep, in sed or in curl", [x for x in PLAIN if ue.unseen_run(x)] == [], [x for x in PLAIN if ue.unseen_run(x)])
start = time.time()
ue.unseen_run("env " + " ".join(f'V{i}="{i}"' for i in range(24)) + " python a.py")
check("  ... and a command with 24 variables in quotes is read in under a second (22 took 1.5 s before the second review, and each one more doubled it)",
      time.time() - start < 1, time.time() - start)

# --------------------------------------------------------------------------------------------------- 3. the verdict
MODEL = "claude-opus-5-6"
WIN = "C:\\Users\\Fabian Cornejo\\r\\plugin"
WIN_MARKET = "C:\\Users\\Fabian Cornejo\\.claude\\plugins\\marketplaces\\econometric-skills\\econometrics"
CASE = {"prompt": "p", "function": r"two_sample\(", "parallel": r"ttest_ind", "expect": ["16,13"]}
CODE = "import sys\nsys.path.insert(0, f'{SKILL_DIR}/scripts')\nimport inference\nprint(inference.two_sample(n, a))\n"


def init_event(arm, plugin):
    ours = [{"name": "econometrics", "path": str(plugin), "source": "econometrics@inline", "version": "9.9.9"}]
    return {"type": "system", "subtype": "init", "claude_code_version": "2.1.339", "model": MODEL,
            "skills": ["econometrics:econometrics"] if arm != "none" else ["other"], "plugins": ours if arm != "none" else []}


def transcript(dest, arm, plugin, cmd="py t.py", printed="16.13", code=CODE, cost=0.5, tool="Bash", file="t.py"):
    lines = [init_event(arm, plugin)]
    for k, (name, inp, out) in enumerate((("Write", {"file_path": file, "content": code}, "ok"),
                                                *((tool, {"command": c}, printed) for c in ([cmd] if isinstance(cmd, str) else cmd)))):
        lines += [{"type": "assistant", "message": {"model": MODEL, "content": [{"type": "tool_use", "id": f"t{k}", "name": name, "input": inp}]}},
                  {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{k}", "content": out}]}}]
    lines.append({"type": "result", "result": "A diferença é 16,13.", "total_cost_usd": cost, "is_error": False, "modelUsage": {MODEL: {}}})
    dest.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return dest


def proc(folder, *modules, restored=False):
    return {"argv": ["py", "t.py"], "restored": restored, "folders": {folder + ("\\scripts" if "\\" in folder else "/scripts"): list(modules)}}


n_t = [0]


def judged(copies, arm="skill", plugin=WIN, **kw):
    """The grade of a transcript with this record beside it (None: no record, a round before v2.12.35)."""
    n_t[0] += 1
    f = transcript(tmp / f"g{n_t[0]}.jsonl", arm, plugin, **({"code": "print(16.13)\n"} if arm == "none" else {}), **kw)
    if copies is not None:
        ue.copies_file(f).write_text(json.dumps(copies), encoding="utf-8")
    return ue.grade(f, CASE, "X", arm=arm, plugin=None if arm == "none" else plugin, model=MODEL)


def verdict(g):
    return g["valid"], g["scripts_confirmed"], g["line"]


CONFIRMED, NO_LINE, NOT_VALID = (True, True, "confirmed"), (True, False, "no line"), (False, False, "not isolated")
mine, theirs, tools_only = proc(WIN, "reporting", "inference"), proc(WIN_MARKET, "reporting"), proc(WIN, "setup_env", "_console")
said = f"econometrics skill 9.9.9 from {WIN}\r\n16.13"
said_other = f"econometrics skill 1.1.1 from {WIN_MARKET}\r\n16.13"
line_pt = f"skill de econometria 1.1.1 em {WIN_MARKET}\r\n16.13"
table = {
    "a process of the copy, nothing on the screen": ([mine], {}, CONFIRMED),
    "a process of the copy that got the variable back": ([mine, proc(WIN, "causal", restored=True)], {}, CONFIRMED),
    "one of the copy and one of the installed plugin": ([mine, theirs], {}, NOT_VALID),
    "the installed plugin only, its line translated on the screen": ([theirs], {"printed": line_pt}, NOT_VALID),
    "the check of the environment only": ([tools_only], {}, NO_LINE),
    "the check of the environment of the installed plugin, and a process of the copy": ([proc(WIN_MARKET, "setup_env", "_console"), mine], {}, CONFIRMED),
    "no process with the skill": ([], {}, NO_LINE),
    "no process with the skill, and the copy's line on the screen": ([], {"printed": said}, NO_LINE),
    "a process of the copy, and the installed plugin's line on the screen": ([mine], {"printed": said_other}, NOT_VALID),
    "a process of the copy, and a run the recorder could not see": ([mine], {"cmd": "py t.py; python -E t.py"}, NO_LINE),
    "a process of the copy, and such a run with the skill out of sight in the command": ([mine], {"cmd": "env -i HOME=$HOME python3 analise.py"}, NO_LINE),
    "a process of the copy that only prepared the folder": ([proc(WIN, "workspace", "_console")], {}, NO_LINE),
}
got = {k: [verdict(judged(c, arm=x, **kw)) for x in ("skill", "injected")] for k, (c, kw, _) in table.items()}
check(f"the verdict with a record, the same in the arms skill and injected: {len(table)} sessions, "
      + "; ".join(f"{k}: {v[2]}" for k, (_, _, v) in table.items()),
      {k: v for k, v in got.items() if v != [table[k][2]] * 2} == {}, {k: v for k, v in got.items() if v != [table[k][2]] * 2})
g = judged([mine, theirs])
check("the reason of a session that is not valid names the folder of the other copy, and the record is in the grade: "
      "processes, how many got the variable back, runs not seen, folders, and the whole record",
      WIN_MARKET in g["invalid_why"] and g["copies"] == {"processes": 2, "restored": 0, "unseen_runs": 0,
                                                         "folders": sorted([WIN + "\\scripts", WIN_MARKET + "\\scripts"]),
                                                         "record": [mine, theirs]}, g)
check("a folder of Linux or macOS is compared the same way",
      verdict(judged([proc("/home/a b/plugin", "causal")], plugin="/home/a b/plugin")) == CONFIRMED
      and verdict(judged([proc("/home/a b/other", "causal")], plugin="/home/a b/plugin")) == NOT_VALID)
g = judged([mine], cmd="py t.py; python -E t.py")
check("the grade counts the commands that hide a process", 
      lambda: (g["copies"]["unseen_runs"] == 1 and judged([mine])["copies"]["unseen_runs"] == 0, g["copies"]))
lines = {t: [c for c in HIDDEN if verdict(judged([mine], cmd=c, tool=t)) != NO_LINE] + [c for c in PLAIN if verdict(judged([mine], cmd=c, tool=t)) != CONFIRMED]
         for t in ("Bash", "PowerShell")}
check(f"each of those {len(HIDDEN)} commands makes a session with a process of the copy 'no line' in the grade itself, and none of the {len(PLAIN)} others "
      "does, in the tools Bash and PowerShell: also with Python in a variable, which the rest of the grade does not take for a run", lines == {"Bash": [], "PowerShell": []}, lines)
g = [judged([mine], cmd=["py t.py", "python -I t.py", '"$PY" -E t.py']), judged([mine], cmd="python -I t.py", printed="Traceback (most recent call last):\nValueError: x"),
     judged([mine], cmd="bash run.sh", code="python -I t.py\n", file="C:/w/run.sh"), judged([mine], cmd="ls", code="python -I t.py\n", file="C:/w/run.sh"),
     judged([mine], cmd="python -I -c 'print(1)'")]
check("each command is counted, one that failed and one with no .py too, and so is a shell script written by the session, when a command names it",
      lambda: ([x["copies"]["unseen_runs"] for x in g] == [2, 1, 1, 0, 1], [x["copies"] for x in g]))
none = {k: judged(c, arm="none") for k, c in {"empty": [], "no record": None, "installed": [theirs], "installed, tools": [proc(WIN_MARKET, "setup_env")]}.items()}
check("the arm none: valid with an empty record, and with none (an older round); not valid with any process that loaded "
      "the skill, the check of the environment too, and the folder is in the reason",
      [none[k]["valid"] for k in none] == [True, True, False, False] and all(WIN_MARKET in none[k]["invalid_why"] for k in ("installed", "installed, tools")),
      {k: (v["valid"], v["invalid_why"]) for k, v in none.items()})
old = {k: judged(None, printed=v) for k, v in {"line": said, "other": said_other, "translated": line_pt, "nothing": "16.13"}.items()}
check("a round before v2.12.35 (no record) is read from the skeleton's line as before: confirmed, not valid, and 'no line' when the "
      "line is translated or missing, never confirmed; the grade says that there was no record",
      [verdict(old[k]) for k in old] == [CONFIRMED, NOT_VALID, NO_LINE, NO_LINE] and all(v["copies"] is None for v in old.values()),
      {k: verdict(v) for k, v in old.items()})

# ------------------------------------------------------------------- 4. a session, a round, regrade, the summary
real_run = subprocess.run
started = []


def fake_claude(cmd, **kw):
    """`claude -p` replaced by the script a session runs, first as it is and then without the variable; prepare's commands do nothing."""
    if cmd[:2] != ["claude", "-p"]:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    env = {**kw["env"], "HOME": str(HOME), "USERPROFILE": str(HOME)}
    started.append(env)
    for drop in (False, True):
        e = {k: v for k, v in env.items() if not (drop and k == "ECONOMETRICS_SKILL_DIR")}
        real_run([sys.executable, str(WORK / "analise.py")], env=e, stdout=subprocess.DEVNULL, check=False)
    arm = "none" if "--plugin-dir" not in cmd else "skill"
    transcript(Path(kw["stdout"].name), arm, COPY, code="print(16.13)\n" if arm == "none" else CODE)
    if hang[0]:
        raise subprocess.TimeoutExpired(cmd, 1)
    return subprocess.CompletedProcess(cmd, 0, "", "")


hang = [False]
(tmp / "one").mkdir()


def session(tag, arm):
    ue.subprocess.run = fake_claude
    try:
        dest = tmp / "one" / f"{tag}.jsonl"
        rc = ue.one_session(COPY, tmp / "one" / f"work {tag}", dest, "pedido", 30, None, arm, model=MODEL)
    finally:
        ue.subprocess.run = real_run
    return rc, dest, json.loads(ue.copies_file(dest).read_text(encoding="utf-8")), ue.grade(dest, CASE, "X", arm=arm, plugin=COPY, model=MODEL)


sk = attempt(lambda: session("skill", "skill"), (None, None, [], {}))
check("one_session, the script run twice, the second time without the variable: both processes are in the record beside the "
      "transcript, from the copy, one with the variable given back; the session is confirmed",
      lambda: (sk[0] == 0 and folders(sk[2]) == IN_COPY and sorted(x["restored"] for x in sk[2]) == [False, True] and verdict(sk[3]) == CONFIRMED
               and sk[1].with_suffix(".record").is_dir(), sk))
no = attempt(lambda: session("none", "none"), (None, None, [], {}))
check("  ... in the arm none nothing is given back, the script reaches the installed plugin and the session is not valid, "
      "although no command names the skill", lambda: (folders(no[2]) == IN_MARKET and not any(x["restored"] for x in no[2])
                                                      and no[3]["valid"] is False and str(MARKET) in no[3]["invalid_why"], no))
inj = attempt(lambda: session("injected", "injected"), (None, None, [], {}))
check("  ... in the arm injected the variable is given back as in the arm skill",
      lambda: (folders(inj[2]) == IN_COPY and sorted(x["restored"] for x in inj[2]) == [False, True] and verdict(inj[3]) == CONFIRMED, inj))
here = os.getcwd()
os.chdir(tmp / "one")
ue.subprocess.run = fake_claude
try:
    rel = attempt(lambda: (ue.one_session(COPY, Path("rel work"), Path("rel.jsonl"), "pedido", 30, None, "skill", model=MODEL),
                           ue.read_copies(Path("rel.jsonl"))), (None, []))
finally:
    ue.subprocess.run = real_run
    os.chdir(here)
check("  ... with --out relative, as in the examples, the recorder's folder is given by its full path and there is a record",
      lambda: (rel[0] == 0 and folders(rel[1]) == IN_COPY and Path(started[-1]["PYTHONPATH"].split(os.pathsep)[0]).is_absolute(), rel))
lost = {}
for how in ("no file, the folder there", "null, the folder there", "null, no folder", "bytes, the folder there", "no file, the folder empty", "damaged, no folder, known", "damaged, the folder there", "damaged, no folder", "no file, no folder", "no file, no folder, known"):
    f = tmp / "one" / f"lost {len(lost)}.jsonl"
    transcript(f, "skill", COPY, printed=f"econometrics skill 9.9.9 from {COPY}\n16.13")
    if "damaged" in how:
        ue.copies_file(f).write_text('[{"argv"', encoding="utf-8")
    if "null" in how:
        ue.copies_file(f).write_text("null", encoding="utf-8")
    if "bytes" in how:
        ue.copies_file(f).write_bytes(b"\xff[]")
    if "folder empty" in how:
        (f.with_suffix(".record") / "seen").mkdir(parents=True)
    if "folder there" in how and sk[1]:
        shutil.copytree(sk[1].with_suffix(".record"), f.with_suffix(".record"))
    lost[how] = attempt(lambda: verdict(ue.grade(f, CASE, "X", arm="skill", plugin=COPY, model=MODEL, record=[proc(str(COPY), "inference")] if "known" in how else None)))
check("a record whose file is lost or damaged is read from the recorder's folder, or from what runs.jsonl keeps; when it is nowhere the session is "
      "'no line', even with the copy's line on the screen, and one of an older round, with none of them, is read from the line",
      lost == {"no file, the folder there": CONFIRMED, "null, the folder there": CONFIRMED, "null, no folder": NO_LINE, "bytes, the folder there": CONFIRMED, "no file, the folder empty": NO_LINE,
               "damaged, no folder, known": CONFIRMED, "damaged, the folder there": CONFIRMED, "damaged, no folder": NO_LINE, "no file, no folder": CONFIRMED,
               "no file, no folder, known": CONFIRMED}, lost)
odd = {}
for how, text in (("an empty list", "[]"), ("a list of something else", "[1]"), ("a process without its folders", '[{"argv": []}]'),
                  ("restored that is no yes or no", json.dumps([{**proc(str(COPY), "inference"), "restored": None}])),
                  ("folders that hold no list of modules", json.dumps([{**proc(str(COPY), "inference"), "folders": {str(COPY): 5}}])),
                  ("a second process that is no record", json.dumps([proc(str(COPY), "inference"), {"argv": [], "restored": False, "folders": {str(COPY): [5]}}]))):
    for known in (True, False):
        f = tmp / "one" / f"odd {len(odd)}.jsonl"
        transcript(f, "skill", COPY, printed=f"econometrics skill 9.9.9 from {COPY}\n16.13")
        ue.copies_file(f).write_text(text, encoding="utf-8")
        odd[how, known] = attempt(lambda: verdict(ue.grade(f, CASE, "X", arm="skill", plugin=COPY, model=MODEL, record=[proc(str(COPY), "inference")] if known else None)))
check("a file that is an empty list, or a list that is no record of processes, does not win over the record runs.jsonl keeps, and does not stop the "
      "grading; with no other record the session is 'no line' (v2.12.36)", odd == {(h, k): CONFIRMED if k else NO_LINE for h, k in odd} and len(odd) == 12, odd)
hang[0] = True
cut = attempt(lambda: session("cut", "skill"), (None, None, [], {}))
hang[0] = False
check("  ... a session cut off for its time keeps the record of what it ran", lambda: (cut[0] == "timeout" and len(cut[2]) == 2, cut))
check("the session's environment has the recorder's folder on PYTHONPATH, and no name in it says that this is a measurement: "
      "the variables added are PYTHONPATH and, with the skill, ECONOMETRICS_SKILL_DIR",
      lambda: (set(ue.session_env(COPY, "skill", {"A": "1"}, tmp)) == {"A", "PYTHONPATH", "ECONOMETRICS_SKILL_DIR"}
               and set(ue.session_env(COPY, "none", {"A": "1"}, tmp)) == {"A", "PYTHONPATH"} and len(started) == 5
               and all(e["PYTHONPATH"].split(os.pathsep)[0].endswith(".record") for e in started), [e.get("PYTHONPATH") for e in started]))

cases_file = tmp / "cases.json"
SRC = {"file": "scripts/inference.py", "old": "x = 1\n", "new": "x = 2\n"}
cases_file.write_text(json.dumps({"cases": {"X": {**CASE, "arms": ["skill", "injected"], "inject": SRC}}}), encoding="utf-8")
(COPY / "scripts" / "inference.py").write_bytes(b"x = 1\r\ny = 2\r\n")
(COPY / ".claude-plugin").mkdir()
(COPY / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "econometrics", "version": "9.9.9"}), encoding="utf-8")


def args(out, **kw):
    return argparse.Namespace(**{**dict(out=str(out), label="t", plugin_dir=str(COPY), cases=["X"], cases_file=str(cases_file), runs=1, max_cost_usd=9.0,
                                        timeout=5, prefix="", dry_run=False, arms=["skill", "injected"], model=MODEL, spent_before=0.0), **kw})


def quiet(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = fn()
        except (Exception, SystemExit) as e:  # noqa: BLE001
            rc = e
    return rc, buf.getvalue()


def recorded_session(plugin, work, dest, request, timeout, files=None, arm="skill", model=None):
    transcript(dest, arm, plugin, printed=f"econometrics skill 9.9.9 from {plugin}\n16.13")
    who = [proc(str(plugin), "inference", restored=arm == "skill")]
    if arm == "injected" and not work.name.endswith("b"):
        who.append(proc(str(MARKET), "inference"))
    ue.copies_file(dest).write_text(json.dumps(who), encoding="utf-8")
    return 0


rc, out = quiet(lambda: ue.run(args(tmp / "round"), session=recorded_session))
recs = attempt(lambda: ue.records(tmp / "round"), [])
check("a round: the session whose record has the installed plugin is not valid and is run again once, the others are confirmed; the summary "
      "says in how many of the sessions that count a process got the variable back, by arm",
      lambda: (rc == 0 and sorted((r["arm"], r["attempt"], r["line"]) for r in recs) == [("injected", 1, "not isolated"), ("injected", 2, "confirmed"), ("skill", 1, "confirmed")]
               and "got it back: skill 1 of 1, injected 0 of 1" in out, (rc, out[-1500:])))
moved = tmp / "moved"
attempt(lambda: shutil.copytree(tmp / "round", moved))
n_changed, _ = quiet(lambda: ue.regrade(moved, cases_file))
check("regrade reads the record again: the same verdicts, 0 changed; with the files taken away it reads the ones kept in runs.jsonl, and the session that ran the installed "
      "plugin stays not valid",
      lambda: (n_changed == 0 and [r["line"] for r in ue.records(moved)] == [r["line"] for r in recs]
               and [f.unlink() for f in (moved / "runs").glob("*.copies.json")] and quiet(lambda: ue.regrade(moved, cases_file))[0] == 0
               and [(r["valid"], r["line"], r["copies"]) for r in ue.records(moved)] == [(r["valid"], r["line"], r["copies"]) for r in recs], (n_changed, [r["line"] for r in ue.records(moved)])))
kept = attempt(lambda: ue.records(tmp / "round"), [])
for r in kept:
    if r["arm"] == "skill":
        (tmp / "round" / "runs" / r["transcript"]).with_suffix(".copies.json").write_text(json.dumps([proc(str(COPY), "_console")]), encoding="utf-8")
n_line, _ = quiet(lambda: ue.regrade(tmp / "round", cases_file))
after = attempt(lambda: ue.records(tmp / "round"), [])
for r in kept:
    if r["arm"] == "skill":
        (tmp / "round" / "runs" / r["transcript"]).with_suffix(".copies.json").write_text(json.dumps(r["copies"]["record"]), encoding="utf-8")
n_back, _ = quiet(lambda: ue.regrade(tmp / "round", cases_file))
check("  ... a session that goes from 'confirmed' to 'no line' counts as changed, with every grade as it was, and so does one that goes back (v2.12.36)",
      lambda: (n_line == 1 and [r["line"] for r in after if r["arm"] == "skill"] == ["no line"] and n_back == 1
               and [[r.get(k) for k in ue.KEYS + ue.FLAGS + ["valid"]] for r in after] == [[r.get(k) for k in ue.KEYS + ue.FLAGS + ["valid"]] for r in kept]
               and [r["line"] for r in ue.records(tmp / "round")] == [r["line"] for r in kept], (n_line, n_back, [r["line"] for r in after])))
check("the recorder works with this Python (the test a round makes before its first session)", ue.recorder_works() == "", ue.recorder_works())
real_root = ue.ROOT
fake_root = tmp / "root"
(fake_root / "tools" / "copy_record").mkdir(parents=True)


def never(*a, **k):
    raise AssertionError("a session was started")


stops = {}
for what, text in (("does nothing", ""), ("writes on the screen", "import sys\nprint('x', file=sys.stderr)\n" + (ROOT / "tools" / "copy_record" / "sitecustomize.py").read_text(encoding="utf-8")),
                   ("gives nothing back", (ROOT / "tools" / "copy_record" / "sitecustomize.py").read_text(encoding="utf-8").replace(
                       'os.environ["ECONOMETRICS_SKILL_DIR"] = copy', "pass")),
                   ("does not say that it gave it back", (ROOT / "tools" / "copy_record" / "sitecustomize.py").read_text(encoding="utf-8").replace(
                       '"restored": restored', '"restored": False')),
                   ("records another folder", (ROOT / "tools" / "copy_record" / "sitecustomize.py").read_text(encoding="utf-8").replace(
                       '{"folder": folder,', '{"folder": folder + "x/y",')),
                   ("ends the process in an error", (ROOT / "tools" / "copy_record" / "sitecustomize.py").read_text(encoding="utf-8").replace(
                       "    atexit.register(at_end)\n", "    atexit.register(lambda: (sys.stdout.flush(), os._exit(5)))\n    atexit.register(at_end)\n"))):
    (fake_root / "tools" / "copy_record" / "sitecustomize.py").write_text(text, encoding="utf-8")
    ue.ROOT, real_one, ue.one_session = fake_root, ue.one_session, never
    try:
        stops[what] = (quiet(lambda: ue.run(args(tmp / "not started"), session=ue.one_session))[0], quiet(lambda: ue.run(args(tmp / "not started", dry_run=True), session=never))[0])
    finally:
        ue.ROOT, ue.one_session = real_root, real_one
check("a recorder that does nothing, that writes on the screen, that gives nothing back or does not say so, that records another folder or ends the process in an error stops the round before its first session, and "
      "the dry run too; no folder is made",
      all(isinstance(e, SystemExit) and "does not work on this computer" in str(e) for v in stops.values() for e in v) and len(stops) == 6
      and not (tmp / "not started").exists(), stops)

sep = [quiet(lambda: ue.run(args(tmp / f"a{os.pathsep}b", dry_run=d), session=never))[0] for d in (True, False)]
inside = tmp / f"c{os.pathsep}d"
inside.mkdir()
os.chdir(inside)
sep.append(quiet(lambda: ue.run(args("rel", dry_run=True), session=never))[0])
os.chdir(here)
check("--out with the separator of PYTHONPATH in its path is refused, in the dry run and with a relative --out too: no session would have a record",
      all(isinstance(e, SystemExit) and "separates the folders of PYTHONPATH" in str(e) for e in sep), sep)

# ----------------------------------------------------------------------- 5. the injected copy, in the dry run and by itself
before = sorted(p.relative_to(tmp).as_posix() for p in (tmp / "round 1").rglob("*"))
rc, out = quiet(lambda: ue.run(args(tmp / "dry", dry_run=True), session=never))
check("--dry-run makes the injected copy of each case that has one and removes it, tries the recorder, starts no session and leaves "
      "no folder; the text of the case is in LF and the file in CRLF",
      rc == 0 and "injected copy for X, made and removed: {'file': 'scripts/inference.py'" in out and "works with this Python" in out
      and not (tmp / "dry").exists() and before == sorted(p.relative_to(tmp).as_posix() for p in (tmp / "round 1").rglob("*")), (rc, out))
cases_file.write_text(json.dumps({"cases": {"X": {**CASE, "arms": ["skill", "injected"], "inject": {**SRC, "old": "x = 9\n"}}}}), encoding="utf-8")
bad = quiet(lambda: ue.run(args(tmp / "dry", dry_run=True), session=never))
only = quiet(lambda: ue.run(args(tmp / "dry", dry_run=True, arms=["skill"]), session=never))
check("  ... a text that is not in the file stops the dry run, as it would stop the round; when the arm injected is not asked, no copy is made",
      isinstance(bad[0], ValueError) and "0 times" in str(bad[0]) and only[0] == 0 and "injected copy" not in only[1], (bad, only))
src = tmp / "src"
(src / "scripts").mkdir(parents=True)
INJ = {}
for k, (text, old_, new_) in {
        "once in LF and once in CRLF": (b"a\nb\nz\r\na\r\nb\r\n", "a\nb\n", "n\n"),
        "twice, one over the other": (b"aXaXa\n", "aXa", "n"),
        "twice, over a line end": (b"a\r\na\r\na\r\n", "a\na\n", "n\n"),
        "one place with both line ends": (b"a\nb\r\nc\n", "a\nb\nc", "n\nm"),
        "not there": (b"a\n", "q", "n"),
        "a lone CR in the new text": (b"a\r\nb\r\n", "a\nb", "n\rm\no"),
        "a lone CR in the text and in the file": (b"a\rb\n", "a\rb", "n"),
        "a lone CR in the file where the text has a line end": (b"a\rb\n", "a\nb", "n"),
        "begins with a line end, the new text does not": (b"a\r\nb\r\n", "\nb", "n"),
        "a pattern's characters are only text": (b"f(x).y+1\n", "f(x).y+1", "\\1 g"),
        "a text in CRLF, a file in LF": (b"a\nb\n", "a\r\nb\r\n", "n\r\n"),
        "a lone CR at the end of the text, a CRLF in the file": (b"a\r\nb\r\n", "a\r", "n"),
        "a new text equal to the old": (b"a\n", "a", "a"),
        "a new text equal to the old but for its line ends": (b"a\r\nb\n", "a\r\nb", "a\nb")}.items():
    (src / "scripts" / "a.py").write_bytes(text)
    dst = tmp / "inj" / k.replace(" ", "_").replace(",", "")
    try:
        ue.write_injected_copy(src, dst, {"file": "scripts/a.py", "old": old_, "new": new_})
        INJ[k] = (dst / "scripts" / "a.py").read_bytes()
    except ValueError as e:
        INJ[k] = str(e).split(" in scripts")[0].replace("inject: the text to replace ", "")
WANT = {"once in LF and once in CRLF": "is 2 times", "twice, one over the other": "is 2 times", "twice, over a line end": "is 2 times",
        "one place with both line ends": "has both kinds of line end", "not there": "is 0 times", "a lone CR in the new text": b"n\rm\r\no\r\n",
        "a lone CR in the text and in the file": b"n\n", "a lone CR in the file where the text has a line end": "is 0 times",
        "begins with a line end, the new text does not": b"an\r\n", "a pattern's characters are only text": b"\\1 g\n",
        "a text in CRLF, a file in LF": b"n\n", "a lone CR at the end of the text, a CRLF in the file": "is 0 times",
        "a new text equal to the old": "inject: the new text is the one it replaces,",
        "a new text equal to the old but for its line ends": "inject: the new text is the one it replaces,"}
check("the injected copy, exactly once: " + "; ".join(f"{k}: {v if isinstance(v, str) else 'replaced'}" for k, v in WANT.items()),
      INJ == WANT, {k: v for k, v in INJ.items() if v != WANT[k]})

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
