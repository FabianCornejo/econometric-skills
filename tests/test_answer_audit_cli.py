"""The command line of tools/answer_audit.py through a real stdout (v2.12.12).

test_answer_audit.py calls main() with stdout redirected to a StringIO, which accepts every character: it passed on
the four CI jobs while the tool raised UnicodeEncodeError on its first real run on Windows, where a redirected stdout
is cp1252 and the answers hold a minus sign U+2212 (validation of v2.12.11 on notebook 1). Here the tool runs in a
child process with PYTHONIOENCODING=cp1252 (strict, what Windows gives a redirected stdout) and its output goes to a
regular file and to a pipe, in text and --json, and to --out.

The expected values are written by hand from the transcript below: 3 minus signs in the final answer and 1 in the
printed warning line.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401  (strings with non-ASCII characters; test_windows_console)

TOOL = ROOT / "tools" / "answer_audit.py"
ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


TMP = Path(tempfile.mkdtemp(prefix="answer_audit_cli_"))
MINUS = "−"
ANSWER = f"O efeito é {MINUS}0,123 (IC {MINUS}0,40 a {MINUS}0,15); atenção: só 12 observações → cautela."
ev = [{"type": "user", "message": {"role": "user", "content": "Qual o efeito?"}},
      {"type": "assistant", "message": {"role": "assistant", "content": [
          {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": "python x.py"}}]}},
      {"type": "user", "message": {"role": "user", "content": [
          {"type": "tool_result", "tool_use_id": "a",
           "content": f"beta = -0.123\nWARNING: só 12 observações; IC {MINUS}0,40 a 0,15"}]}},
      {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": ANSWER}]}}]
TR = TMP / "sessão com espaço.jsonl"
TR.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ev) + "\n", encoding="utf-8")

ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
ENV["PYTHONIOENCODING"] = "cp1252"


def run(args, channel, tool=TOOL):
    """Run the tool; channel 'file' sends stdout to a regular file, 'pipe' to a pipe. Returns (rc, bytes, stderr)."""
    cmd = [sys.executable, str(tool)] + args
    if channel == "file":
        out = TMP / f"stdout_{len(list(TMP.iterdir()))}.txt"
        with open(out, "wb") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, env=ENV, timeout=120)
        return r.returncode, out.read_bytes(), r.stderr.decode("utf-8", "replace")
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV, timeout=120)
    return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")


def minus_in_json(data):
    obj = json.loads(data.decode("ascii"))
    return sum(json.dumps(o, ensure_ascii=False).count(MINUS) for o in obj)


js = {}
for ch in ("file", "pipe"):
    rc, data, err = run(["--json", str(TR)], ch)
    js[ch] = data
    check(f"--json to a {ch} with cp1252 stdout: exit 0, no UnicodeEncodeError", rc == 0 and "UnicodeEncodeError" not in err,
          f"rc={rc} {err[-200:]}")
    check(f"--json to a {ch}: pure ASCII", rc == 0 and all(b < 128 for b in data))
    if rc == 0:
        obj = json.loads(data.decode("ascii"))
        nums = [x["number"] for x in obj[0]["numbers"]]
        check(f"--json to a {ch}: the 3 negative numbers of the answer keep their minus sign",
              [x for x in nums if x.startswith(MINUS)] == [f"{MINUS}0,123", f"{MINUS}0,40", f"{MINUS}0,15"]
              and not any(x.startswith("?") for x in nums), str(nums))
        check(f"--json to a {ch}: the printed warning keeps its 1 minus sign",
              [w["text"].count(MINUS) for w in obj[0]["warnings"]] == [1], str(obj[0]["warnings"])[:200])
        check(f"--json to a {ch}: the accents of the warning come back (só, observações)",
              any("observações" in json.dumps(w, ensure_ascii=False) for w in obj[0].get("warnings", [])),
              json.dumps(obj[0].get("warnings"), ensure_ascii=False)[:200])
check("--json gives the same bytes through a file and a pipe", js["file"] == js["pipe"])

rc, data, err = run([str(TR)], "file")
check("text report to a file with cp1252 stdout: exit 0", rc == 0 and "UnicodeEncodeError" not in err, err[-200:])
check("text report to a file: written in UTF-8 with the minus signs (_console switches a file to UTF-8)",
      rc == 0 and data.decode("utf-8", "replace").count(MINUS) >= 3, data[:200])
rc, data, err = run([str(TR)], "pipe")
check("text report to a pipe with cp1252 stdout: exit 0 (the run never stops on a character)",
      rc == 0 and "UnicodeEncodeError" not in err, err[-200:])
check("text report to a pipe: cp1252 text, the minus signs replaced by '?' and the accents kept (documented; use --out)",
      rc == 0 and MINUS.encode("utf-8") not in data and b"?" in data and "observações".encode("cp1252") in data)

def utf8(path):
    """The file as UTF-8 text, or "" when it is missing or not UTF-8 (a FAIL, not a crash of this file)."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


out_txt, out_js = TMP / "relatório.txt", TMP / "relatório.json"
rc, data, err = run([str(TR), "--out", str(out_txt)], "pipe")
check("--out: exit 0 and nothing printed", rc == 0 and data == b"", f"rc={rc} {data[:80]!r} {err[-200:]}")
check("--out: the file is UTF-8 with the minus signs and the accents",
      utf8(out_txt).count(MINUS) >= 3 and "observações" in utf8(out_txt))
check("--out: LF line ends on every platform", out_txt.exists() and b"\r\n" not in out_txt.read_bytes())
rc, data, err = run(["--json", str(TR), "--out", str(out_js)], "pipe")
check("--json --out: the same bytes as --json printed (plus nothing)",
      rc == 0 and data == b"" and out_js.exists() and out_js.read_bytes() == js["file"].replace(b"\r\n", b"\n"),
      f"{len(out_js.read_bytes()) if out_js.exists() else None} vs {len(js['file'])}")
out_one = TMP / "um legível.txt"           # a new path: the file of the checks above must not answer for this one
rc, data, err = run([str(TMP / "não existe.jsonl"), str(TR), "--out", str(out_one)], "pipe")
check("--out with one unreadable file: exit 2, the message on stderr, the readable one in the file",
      rc == 2 and "cannot read" in err and utf8(out_one).count(MINUS) >= 3, f"rc={rc} {err[-200:]}")
rc, data, err = run([str(TR), "--out", str(TMP / "pasta que não existe" / "r.txt")], "pipe")
check("--out into a folder that does not exist: exit 2, one line on stderr, no traceback (review r1 S3-1)",
      rc == 2 and "cannot write" in err and "Traceback" not in err, f"rc={rc} {err[-300:]}")
rc, data, err = run([str(TR), "--out", str(TMP)], "pipe")
check("--out naming a folder: exit 2, no traceback", rc == 2 and "cannot write" in err and "Traceback" not in err,
      f"rc={rc} {err[-300:]}")

# a lone surrogate in the answer (a cut emoji: JSON "\ud83d" with no pair) and a written --out left whole (review r2)
sur = TMP / "surrogate.jsonl"     # the case of review r2: the cut emoji falls in the context of a listed number
sur_ev = ev[:2] + [{"type": "user", "message": {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "a", "content": f"beta = -0.123\nIC {MINUS}0,40 a 0,15"}]}},
    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": ANSWER + " fim \ud83d"}]}}]
sur.write_text("\n".join(json.dumps(e, ensure_ascii=True) for e in sur_ev) + "\n", encoding="utf-8")
for ch in ("file", "pipe"):
    rc, data, err = run([str(sur)], ch)
    check(f"a lone surrogate in the answer: text report to a {ch}, exit 0 and no traceback (review r2 S3-3)",
          rc == 0 and "Traceback" not in err, f"rc={rc} {err[-300:]}")
out_sur = TMP / "surrogate.txt"
rc, data, err = run([str(sur), "--out", str(out_sur)], "pipe")
check("a lone surrogate in the answer with --out: exit 0, UTF-8 file with the surrogate written as the text \\ud83d",
      rc == 0 and "fim \\ud83d" in utf8(out_sur) and utf8(out_sur).count(MINUS) >= 3, f"rc={rc} {err[-300:]}")
rc, data, err = run(["--json", str(sur)], "pipe")
check("a lone surrogate in the answer with --json: exit 0, ASCII", rc == 0 and all(b < 128 for b in data), err[-300:])
check("--out leaves no temporary file beside the report", not list(TMP.glob("*.tmp")), list(TMP.glob("*.tmp")))
blocked = TMP / "bloqueado.txt"
blocked.mkdir()                                     # a folder where the report should go: the rename must fail
rc, data, err = run([str(TR), "--out", str(blocked)], "pipe")
check("--out onto a folder: exit 2, the folder untouched and no temporary file left (written whole or not at all)",
      rc == 2 and blocked.is_dir() and not list(TMP.glob("*.tmp")), f"rc={rc} {err[-200:]} {list(TMP.glob('*.tmp'))}")

# a copy of tools/ alone (without econometrics/scripts/_console.py) still runs, with a strict cp1252 stdout (r1 S3-2)
import shutil  # noqa: E402
lone = TMP / "só tools"
shutil.copytree(ROOT / "tools", lone / "tools", ignore=shutil.ignore_patterns("__pycache__", "py_reference",
                                                                              "r_reference"))
for ch in ("file", "pipe"):
    rc, data, err = run(["--json", str(TR)], ch, tool=lone / "tools" / "answer_audit.py")
    check(f"a copy of tools/ without _console.py: --json to a {ch} with cp1252 stdout, exit 0 and the same bytes",
          rc == 0 and data == js[ch], f"rc={rc} {err[-200:]}")
rc, data, err = run([str(TR)], "pipe", tool=lone / "tools" / "answer_audit.py")
check("a copy of tools/ without _console.py: text report to a pipe, exit 0", rc == 0 and "UnicodeEncodeError" not in err,
      f"rc={rc} {err[-200:]}")

# usage_evals.py prints the prefix and the label it is given and skill names read from a transcript (review r1 S2-1)
UE = ROOT / "tools" / "usage_evals.py"
ue_args = ["run", "--out", str(TMP / "ue"), "--label", f"rótulo {MINUS}", "--dry-run", "--runs", "1", "--model", "claude-opus-5-6",
           "--prefix", f"Responda com o sinal {MINUS} e setas →"]
for ch in ("file", "pipe"):
    rc, data, err = run(ue_args, ch, tool=UE)
    check(f"usage_evals.py --dry-run with a prefix holding − and → to a {ch} with cp1252 stdout: exit 0",
          rc == 0 and "UnicodeEncodeError" not in err and b"sessions" in data, f"rc={rc} {err[-300:]}")

doc = TOOL.read_text(encoding="utf-8")
check("the docstring tells Windows users to use --out", "--out FILE writes the report in UTF-8" in doc
      and "use it on Windows" in doc)

# Guard: every tool either makes its console output tolerant or is listed here with the reason it needs nothing.
# A tool that prints text read from a transcript or an answer belongs in the first group, with a test like this one.
# markers on the call, not on a def or a comment (review r2 S3-4); the behaviour is tested above
TOLERANT = {"answer_audit.py": 'spec_from_file_location("usage_evals"', "usage_evals.py": "\ntolerant_output()\n",
            "routing_evals.py": "stream.reconfigure(errors=\"replace\")",
            "data_files.py": "\n    sys.stdout.reconfigure(errors=\"replace\")"}
NO_NEED = {"coverage_report.py": "prints function names and an em dash, which cp1252 has",
           "mc_emm.py": "prints ASCII only",
           "validation_diffs.py": "prints function names; imports the skill's modules, which import _console"}
tools = sorted(p.name for p in (ROOT / "tools").glob("*.py"))
check("every tools/*.py is classified (tolerant output or a stated reason for none)",
      set(tools) == set(TOLERANT) | set(NO_NEED), str(sorted(set(tools) ^ (set(TOLERANT) | set(NO_NEED)))))
for name, marker in TOLERANT.items():
    check(f"{name} makes its output tolerant ({marker!r})", marker in (ROOT / "tools" / name).read_text(encoding="utf-8"))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if sum(ok) == len(ok) else 1)
