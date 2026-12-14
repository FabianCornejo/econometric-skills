"""v2.12.11: version, CHANGELOG and counts; SKILL.md unchanged since v2.12.9; while 2.12.11 is the current version,
every file of econometrics/ equal to v2.12.10's except the SKILL_VERSION line (this release changes only tools/,
tests/ and the README). The tool itself is tested in tests/test_answer_audit.py.

Run from the repository root:  python3 tests/test_v21211.py
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


# ------------------------------------------------------------------ 1. version, CHANGELOG, counts
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.12.11 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)] if title in ch else ""
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.11 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.11 CHANGELOG entry "
      "comes before v2.12.10",
      vt(reporting.SKILL_VERSION) >= (2, 12, 11) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.10 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("no placeholder left in the entry, the README or the marketplace; the entry gives its count of checks and files",
      "PLACEHOLDER" not in e + read("README.md") + read(".claude-plugin/marketplace.json") and bool(n_ch), e[-300:])
check("README and marketplace give the same number of checks, at least the one this entry states (more than "
      "v2.12.10's 5964)",
      bool(n_mk and n_rd and n_ch) and n_mk.group(1) == n_rd.group(1) and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5964,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.group(1)))
n_files = len(list((ROOT / "tests").glob("test_*.py")))
check("the entry names the tool and the two new test files, and its file count is not above the number of test files",
      all(f"`{f}`" in e for f in ("tools/answer_audit.py", "test_answer_audit.py", "test_v21211.py"))
      and bool(n_ch) and int(n_ch.group(2)) <= n_files, (n_ch and n_ch.group(2), n_files))
check("the entry says the skill does not change and there is no routing round, gives the measured chance rates "
      "and what the tool does not catch",
      "**No change to the skill:**" in e and "no routing round" in e and "60%, 28%, 3% and 0%" in e
      and "73%, 49%, 6% and 1%" in e and "**Not caught" in e and "does not judge the interpretation" in e
      and "**Independent review r1 of v2.12.11**" in e and "**Independent review r2 of v2.12.11**" in e)
check("the README lists the tool under tools/ and in the list of evals",
      "answer_audit.py: the checklist" in read("README.md") and "**Answer audit** (`python tools/answer_audit.py" in read("README.md"))

# ------------------------------------------------------------------ 2. the skill unchanged
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.9")
check("SKILL.md minus the documented pairs of later versions is the v2.12.9 file, byte for byte (this release adds "
      "none)", not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest()
      == "985ab05f05e8074e75f9eb7b8f7b044223c495f3603e55a095bfff20ec817f46", bad)
if reporting.SKILL_VERSION == "2.12.11":
    h = hashlib.sha256()
    # the files git tracks (review r1 S3-6: a clone where the routing evals ran has econometrics/evals/results/,
    # ignored by git); without git, every file but __pycache__ and evals/results
    try:
        ls = subprocess.run(["git", "-C", str(ROOT), "ls-files", "econometrics"], capture_output=True, text=True,
                            timeout=60)
        files = sorted(ls.stdout.split("\n")) if ls.returncode == 0 and ls.stdout.strip() else None
        files = [f for f in files if f] if files else None
    except (OSError, subprocess.SubprocessError):
        files = None
    if files is None:
        files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts and "results" not in p.parts)
    for f in files:
        b = (ROOT / f).read_bytes().replace(b"\r\n", b"\n")
        if f == "econometrics/scripts/reporting.py":
            b = b.replace(b'SKILL_VERSION = "2.12.11"', b'SKILL_VERSION = "X"')
        h.update(f.encode() + b"\0" + hashlib.sha256(b).digest())
    check("every file of econometrics/ (177) equals v2.12.10's, the SKILL_VERSION line aside",
          len(files) == 177 and h.hexdigest() == "5dd626691e583b5b8afe908c770ffd8066d83cfa4c1353957dfca49fcd9b0f57",
          (len(files), h.hexdigest()))
else:
    print("SKIP the econometrics/ tree check: it holds only while 2.12.11 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if sum(ok) == len(ok) else 1)
