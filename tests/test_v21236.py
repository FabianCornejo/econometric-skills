"""v2.12.36: reporting.deliverable_check prints, last, one line about the answer that comes next; the usage harness follows a script the shell
wrote. The line itself is fixed in tests/test_reporting.py and the harness in tests/test_usage_evals.py; here, that nothing else of the
package changed, and that the copy without the line, the other arm of the measure, prints what v2.12.35 printed.

Run from the repository root:  python3 tests/test_v21236.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import usage_evals as ue  # noqa: E402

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


def raw(rel):
    p = ROOT / rel
    return p.read_bytes().replace(b"\r\n", b"\n") if p.is_file() else b""


def version(v):
    return tuple(int(x) for x in v.split("."))


REP = "econometrics/scripts/reporting.py"
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 36)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.36 — ", 1)[1].split("\n## v2.12.35 — ", 1)[0] if "## v2.12.36 — " in cl else ""
check("version 2.12.36 or later in reporting.py and the marketplace; the v2.12.36 entry of the CHANGELOG exists, before "
      "v2.12.35's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 36) and version(mkt["version"]) >= (2, 12, 36)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.36 — ") < cl.index("## v2.12.35 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- the copy without the line
# what the arm injected of L1 and L2 took out in the measure of v2.12.36; since v2.12.37 the cases take out another text.
# The clause of the line about tests that do not reject is the one of v2.12.40 (it changed then; the rest of the line is that of v2.12.36)
INJECT = {"file": "scripts/reporting.py", "old": '    if show:\n'
                 '        _out("  Before you write the answer, which this check does not read: round each number from its full value, not from "\n'
                 '             "a printed rounding; beside a clustered standard error say the level and the number of clusters; each test "\n'
                 '             "that does not reject goes in its own table row or sentence, with its own interval and its own detectable "\n'
                 '             "effect; say which results came from code written for this session, not from a function of the skill")\n'
                 '    return out\n',
          "new": "    return out\n"}
DOC_LINE = b"    With show=True the last line (v2.12.36) is about the answer, which comes next; it reports nothing that was checked.\n"
FIRST = "  Before you write the answer"
RULES = "econometrics/references/interpretation-rules.md"
RULES_CHANGED = [('Rounding a printed number to 2–3 significant digits is fine, unless what is cut from it is exactly a 5, with or without zeros after it (0.975, 0.9750): the printed number may itself be rounded (0.975 printed for 0.9747 is 0.97, not 0.98), so print it with more places and round from that (v2.12.36); recomputing it is not.',
                  'Rounding a printed number to 2–3 significant digits is fine; recomputing it is not.'),
                 ('the call is asked of no script; the line that says FAILED, printed with `show=True` before the findings, says so, and so does the message of the finding.',
                  'the call is asked of no script, and the last printed line says so.')]


def _copy(crlf=False):
    """reporting.py of the copy the arm injected gave a session, made from the plugin's folder as it is or checked out with CRLF."""
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "src"
        (src / "scripts").mkdir(parents=True)
        text = raw(REP)
        (src / "scripts" / "reporting.py").write_bytes(text.replace(b"\n", b"\r\n") if crlf else text)
        ue.write_injected_copy(src, Path(t) / "dst", INJECT)
        return (Path(t) / "dst" / "scripts" / "reporting.py").read_bytes()


def _same_change():
    a, b, now = _copy(), _copy(True), raw(REP)
    gone = len(now) - len(a)
    return (b == a.replace(b"\n", b"\r\n") and FIRST.encode() in now and FIRST.encode() not in a
            and now.startswith(a[:100]) and gone > 300), (gone, len(now))


def _printed(folder):
    """What deliverable_check of the scripts in `folder` prints for a script that passes, one that does not, and show=False, in a new process."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import reporting as r\n"
            "for a in ('good.py', 'bad.py'):\n    r.deliverable_check(a)\nr.deliverable_check('good.py', show=False)\n")
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "good.py").write_text("import reporting\nreporting.run_manifest(simulated=True)\n", encoding="utf-8")
        (Path(t) / "bad.py").write_text("x = 1\n", encoding="utf-8")
        p = subprocess.run([sys.executable, "-c", code, str(folder)], cwd=t, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
        return p.returncode, p.stdout


def _two_arms():
    with tempfile.TemporaryDirectory() as t:
        other = Path(t) / "scripts"
        shutil.copytree(ROOT / "econometrics" / "scripts", other, ignore=shutil.ignore_patterns("__pycache__"))
        (other / "reporting.py").write_bytes(_copy())
        rc1, with_line = _printed(ROOT / "econometrics" / "scripts")
        rc2, without = _printed(other)
    lines = with_line.splitlines()
    kept = [x for x in lines if not x.startswith(FIRST)]
    return (rc1 == rc2 == 0 and kept == without.splitlines() and len(lines) - len(kept) == 2 and FIRST not in without
            and lines[-1].startswith(FIRST)), (rc1, rc2, with_line, without)


check("the arm injected of the measure of v2.12.36 takes the line about the answer out of reporting.py and nothing else, from a file "
      "in LF or in CRLF", _same_change)
check("  ... run, the copy prints what the package prints but for that line, which is there once for each call with show=True (a script "
      "that passes and one that does not) and never with show=False", _two_arms)

if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.36, and so does the version of the graders",
          lambda: mkt["version"] == "2.12.36" and cl.split("\n## ", 2)[1].startswith("v2.12.36 — ") and ue.GRADER == "2.12.36")
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    def _package():
        h = hashlib.sha256()
        for f in files:
            data = _copy().replace(b'SKILL_VERSION = "2.12.36"', b'SKILL_VERSION = "2.12.35"').replace(DOC_LINE, b"") if f == REP else raw(f)
            if f == RULES:                         # the two sentences changed after the review: each is there once, word for word
                if any(data.count(new.encode()) != 1 for new, _ in RULES_CHANGED):
                    return False, "a sentence of interpretation-rules.md is not the one of v2.12.36"
                for new, old in RULES_CHANGED:
                    data = data.replace(new.encode(), old.encode())
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            packed = z.read("econometrics/scripts/reporting.py").replace(b"\r\n", b"\n")
        return (len(files) == 66 and h.hexdigest() == "6bca0775a5259b06659c4ec9a636da3fcfd9e2c3a5926682ffc1d43c6388d0b4" and packed == raw(REP),
                (len(files), h.hexdigest(), packed == raw(REP)))

    check("the package is that of v2.12.35 but for the version number, the line, the sentence of the docstring that speaks of it and two "
          "sentences of interpretation-rules.md (rounding a printed number that ends in a 5; which line says FAILED): the "
          "66 files of the scripts, the references, SKILL.md, the entry points, the hooks and the agents, with those three undone, have "
          "the SHA-256 of that release (of all of them); the line is in the packed file", _package)
else:
    print("SKIP the three places and the files of v2.12.35: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
