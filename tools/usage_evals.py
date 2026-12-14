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
        the expected function, and its output has no Traceback and no line that starts with an error's name;
    G3  the same computation another way (statsmodels, scipy, a formula by hand) was executed; "G3 without G2" is the
        failure this tool exists to catch. "G2_G3_same_run" marks a run that has both: the output does not say which
        gave the number (a try/except that falls back), so read those transcripts by hand. Not told apart: a
        package of PyPI with the name of one of the skill's modules (inference, causal, risk and others exist);
    G4  the final answer has the expected numbers and not the forbidden text.

Why `claude -p` and not `claude plugin eval`: on Windows `plugin eval` refuses every case that needs Bash ("sandbox
required but unavailable", Claude Code 2.1.336). The version measured is a copy of this repository's plugin, loaded
with --plugin-dir in a folder prepared by workspace.py where the installed plugin is turned off, so the installed
version does not answer in its place. A slash command does not expand in `-p`: to force an entry point, pass a text
prefix such as --prefix "Use a skill econometrics:statistics.".

Usage (from the repository root; runs on your Claude account and consumes its quota):
    python tools/usage_evals.py run --out results/usage-1 --label main            # 5 runs per case
    python tools/usage_evals.py run --out results/usage-2 --label main --cases P1 --runs 2 --max-cost-usd 3
    python tools/usage_evals.py run --out results/usage-3 --label main --dry-run  # the plan, no model call
    python tools/usage_evals.py grade <transcript.jsonl> --case P1                # grade one transcript
    python tools/usage_evals.py summary results/usage-1
The dollar figures are list prices reported by Claude Code; on a subscription what is spent is quota. Not part of the
packaged skill: someone who installs the skill never runs this.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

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
        "G2_G3_same_run", "G4"]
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


def load_cases(path: Path = CASES_FILE) -> dict:
    """The cases of a JSON file, each checked: a prompt, the three regexes compile, expect is a list."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))["cases"]
    for name, c in cases.items():
        missing = [k for k in ("prompt", "function", "parallel", "expect") if k not in c]
        if missing or not isinstance(c["expect"], list) or not c["prompt"].strip():
            raise ValueError(f"case {name}: needs prompt, function, parallel and expect (a list); missing {missing}")
        for rx in [c["function"], c["parallel"], c.get("forbid") or "x", *c["expect"]]:
            re.compile(rx)
    return cases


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
    uses, results, texts, final, cost = {}, {}, [], None, None
    injected, order = [], []
    for o in events(path):
        t = o.get("type")
        if t == "result":
            final, cost = o.get("result"), o.get("total_cost_usd")
            continue
        content = (o.get("message") or {}).get("content")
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
                uses[b["id"]] = (b.get("name"), b.get("input") or {})
                order.append(b["id"])
            elif b.get("type") == "tool_result":
                c = b.get("content")
                s = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                results[b.get("tool_use_id")] = (s, bool(b.get("is_error")))
            elif b.get("type") == "text" and t == "assistant":
                texts.append(b.get("text", ""))
            elif b.get("type") == "text" and t == "user":
                injected.append(b.get("text", ""))
    if final is None and texts:
        final = texts[-1]
    return {"uses": uses, "order": order, "results": results, "final": final or "", "cost": cost,
            "injected": injected}


def grade(path: Path, case: dict, name: str = "", imports: str | None = None) -> dict:
    """G1 to G4 of one transcript for one case (a dict of usage_cases.json)."""
    p = parse(path)
    skills = [inp.get("skill", "") for n, inp in (p["uses"][i] for i in p["order"]) if n == "Skill"]
    written, executed = {}, []                     # file path -> content now; (Python code run, output, failed)
    for i in p["order"]:
        tool, inp = p["uses"][i]
        if tool == "Write":
            written[str(inp.get("file_path", ""))] = str(inp.get("content", ""))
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
            if not re.search(PYTHON, cmd) and not any(runs_file(cmd, Path(fp).name) for fp in written):
                continue                           # cat, ls, grep, pip: nothing of the analysis ran
            ran = [fp for fp in written if Path(fp).name and runs_file(cmd, Path(fp).name)]
            by_name = {}
            for fp in ran:                         # two files of one name: the one whose path is in the command,
                by_name.setdefault(Path(fp).name, []).append(fp)        # otherwise the last one written
            code = cmd
            for fps in by_name.values():
                named = [fp for fp in fps if fp in cmd or fp.replace("\\", "/") in cmd.replace("\\", "/")]
                code += "\n" + written[(named or fps)[-1]]
            out, err = p["results"].get(i, ("", False))
            executed.append((code, out, bool(err or FAILED.search(out))))
    f, par = re.compile(case["function"]), re.compile(case["parallel"])
    imp = re.compile(imports or skill_import_pattern())

    def calls(c):                                  # the function used, not its definition (def name( in a grep or
        return any(not re.search(r"\bdef\s+$", c[:m.start()]) for m in f.finditer(c))    # in a copy written by hand)

    g2 = any(calls(c) and imp.search(c) and not bad for c, _, bad in executed)
    g3 = any(par.search(c) for c, _, _ in executed)
    # the function and the other route in one run that did not fail: the number may have come from either (a
    # try/except that falls back): read these by hand
    both = any(calls(c) and imp.search(c) and par.search(c) and not bad for c, _, bad in executed)
    text = p["final"]
    seen = "\n".join(p["injected"]) + "\n".join(s for s, _ in p["results"].values())
    forbid = case.get("forbid")
    forbidden = bool(forbid and re.search(forbid, text))
    return {"case": name, "skills": skills,
            "G1": any(s.startswith("econometrics:") for s in skills),
            "account_skill": any(s.startswith("anthropic-skills:") for s in skills),
            "main_loaded": "econometrics:econometrics" in skills or "# Applied econometrics" in seen,
            "gate_loaded": "econometrics:statistics" in skills or "# Statistics (entry point)" in seen,
            "G2": g2, "G2_tried": any(f.search(c) for c, _, _ in executed), "G3": g3, "G3_without_G2": g3 and not g2,
            "G2_G3_same_run": both,
            "G4": all(re.search(e, text) for e in case["expect"]) and not forbidden,
            "n_exec": len(executed), "cost": p["cost"], "forbidden_in_answer": forbidden}


# ----------------------------------------------------------------------------------------------- running
def session_command(plugin: Path) -> list[str]:
    """The `claude -p` command of one session; the request goes on its standard input."""
    return ["claude", "-p", "--plugin-dir", str(plugin), "--output-format", "stream-json", "--verbose",
            "--max-turns", "40", "--allowedTools", *ALLOWED]


def plan(cases: list[str], runs: int) -> list[tuple[str, int]]:
    """(case, run) in the order they run: the cases interleaved, so a cut-off run still covers every case."""
    return [(c, i) for i in range(1, runs + 1) for c in cases]


def write_plugin_copy(dst: Path) -> dict:
    """A copy of this repository's plugin that --plugin-dir can load (tools/routing_evals.write_plugin_copy)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import routing_evals
    routing_evals.write_plugin_copy(dst)
    return json.loads((dst / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))


def prepare(folder: Path, scripts: Path) -> None:
    """A clean folder: workspace.py turns the other plugins off, and the installed copy of this plugin is turned
    off too, so the copy given by --plugin-dir is the one that answers."""
    folder.mkdir(parents=True)
    subprocess.run([sys.executable, str(scripts / "workspace.py"), str(folder)], check=True,
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
    subprocess.run(["claude", "plugin", "disable", PLUGIN_ID, "--scope", "project"], cwd=folder, check=True,
                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                   shell=(sys.platform == "win32"))


def one_session(plugin: Path, work: Path, dest: Path, request: str, timeout: int):
    """Run one session in `work`, its stream-json output saved to `dest`. Returns the exit code or "timeout"."""
    prepare(work, plugin / "scripts")
    try:
        with dest.open("wb") as fh:
            return subprocess.run(session_command(plugin), input=request.encode("utf-8"), stdout=fh,
                                  stderr=subprocess.STDOUT, cwd=work, timeout=timeout,
                                  shell=(sys.platform == "win32")).returncode
    except subprocess.TimeoutExpired:
        return "timeout"


def run(a, session=one_session) -> int:
    cases = load_cases(Path(a.cases_file))
    unknown = [c for c in a.cases if c not in cases]
    if unknown:
        sys.exit(f"unknown case(s) {unknown}; the file has {sorted(cases)}")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"--out must be a new or empty folder: {out}")
    todo = plan(a.cases or sorted(cases), a.runs)
    prefix = (a.prefix.strip() + " ") if a.prefix else ""
    print(f"{len(todo)} sessions ({len(a.cases or cases)} cases x {a.runs} runs); cap US$ {a.max_cost_usd} at list price")
    if a.dry_run:
        for c, i in todo:
            print(f"  {c} run {i}: {prefix}{cases[c]['prompt'][:70]}...")
        return 0
    (out / "runs").mkdir(parents=True)
    if a.plugin_dir:
        plugin = Path(a.plugin_dir).resolve()
        manifest = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    else:
        plugin = (out / "plugin").resolve()
        manifest = write_plugin_copy(plugin)
    print(f"plugin {manifest['version']} at {plugin}")
    imports = skill_import_pattern(plugin / "scripts")
    spent, blind = 0.0, 0
    with (out / "runs.jsonl").open("a", encoding="utf-8") as log:
        for case, i in todo:
            if a.max_cost_usd is not None and spent >= a.max_cost_usd:      # a cap of 0 starts no session
                print(f"cap reached (US$ {spent:.2f}): stopping before {case} run {i}")
                break
            if blind >= 2:
                # a session cut off (a timeout) has no result event and no cost: with two in a row the cap cannot
                # be enforced, and every session would run whatever the cap
                print(f"two sessions in a row ended without a cost: stopping before {case} run {i} (the cap of US$ "
                      f"{a.max_cost_usd} cannot be enforced; raise --timeout or check the sessions)")
                break
            dest = out / "runs" / f"{case}__run{i}.jsonl"
            t0 = time.time()
            rc = session(plugin, out / "work" / f"{case}_{i}", dest, prefix + cases[case]["prompt"], a.timeout)
            g = grade(dest, cases[case], case, imports)
            spent += g["cost"] or 0.0
            blind = blind + 1 if g["cost"] is None else 0
            rec = {"label": a.label, "prefix": prefix.strip(), "version": manifest["version"], "run": i, "rc": rc,
                   "seconds": round(time.time() - t0), **g}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            print(json.dumps(rec, ensure_ascii=False))
    print(f"spent (list price): US$ {spent:.2f}")
    print(summary(out))
    return 0


def summary(out: Path) -> str:
    """The table of runs.jsonl: per case, how many runs met each grade; also written to summary.md."""
    recs = [json.loads(ln) for ln in (Path(out) / "runs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines = ["| case | n | " + " | ".join(KEYS) + " | cost |", "|---" * (len(KEYS) + 3) + "|"]
    for c in sorted({r["case"] for r in recs}) + ["total"]:
        rs = [r for r in recs if c in ("total", r["case"])]
        lines.append(f"| {c} | {len(rs)} | " + " | ".join(str(sum(bool(r[k]) for r in rs)) for k in KEYS)
                     + f" | {sum(r['cost'] or 0 for r in rs):.2f} |")
    txt = "\n".join(lines)
    (Path(out) / "summary.md").write_text(txt + "\n", encoding="utf-8")
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run sessions and grade them (consumes quota)")
    r.add_argument("--out", required=True, help="a new or empty folder for transcripts, work folders and the summary")
    r.add_argument("--label", required=True, help="a name for this round, written in every record")
    r.add_argument("--plugin-dir", help="a plugin copy to measure (default: a copy of this repository, made in --out)")
    r.add_argument("--cases", nargs="+", default=[], help="case names (default: all of the cases file)")
    r.add_argument("--cases-file", default=str(CASES_FILE))
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--max-cost-usd", type=float, default=15.0, help="stop starting sessions once this is spent")
    r.add_argument("--timeout", type=int, default=900, help="seconds per session")
    r.add_argument("--prefix", default="", help='text before the request, e.g. "Use a skill econometrics:statistics."')
    r.add_argument("--dry-run", action="store_true", help="print the plan and stop: no folder, no model call")
    g = sub.add_parser("grade", help="grade one transcript (stream-json or a session .jsonl)")
    g.add_argument("path")
    g.add_argument("--case", required=True)
    g.add_argument("--cases-file", default=str(CASES_FILE))
    s = sub.add_parser("summary", help="rebuild the table of a results folder")
    s.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "grade":
        cases = load_cases(Path(a.cases_file))
        print(json.dumps(grade(Path(a.path), cases[a.case], a.case), ensure_ascii=False, indent=1))
        return 0
    print(summary(Path(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
