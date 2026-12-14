"""v2.12.12: version, CHANGELOG and counts; SKILL.md unchanged since v2.12.9; while 2.12.12 is the current version,
every file of econometrics/ but scripts/reporting.py, survival.py and specification.py equal to v2.12.11's. The
behaviour is tested in tests/test_reporting.py (the note on the standard errors) and tests/test_answer_audit_cli.py.

Run from the repository root:  python3 tests/test_v21212.py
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
title = "## v2.12.12 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)] if title in ch else ""
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.12 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.12 CHANGELOG entry "
      "comes before v2.12.11",
      vt(reporting.SKILL_VERSION) >= (2, 12, 12) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.11 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("no placeholder left in the entry, the README or the marketplace; the entry gives its count of checks and files",
      "PLACEHOLDER" not in e + read("README.md") + read(".claude-plugin/marketplace.json") and bool(n_ch), e[-300:])
check("README and marketplace give the same number of checks, at least the one this entry states (more than "
      "v2.12.11's 6071)",
      bool(n_mk and n_rd and n_ch) and n_mk.group(1) == n_rd.group(1) and int(n_rd.group(1)) >= int(n_ch.group(1)) > 6071,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.group(1)))
n_files = len(list((ROOT / "tests").glob("test_*.py")))
check("the entry names the two new test files, and its file count is not above the number of test files",
      all(f"`{f}`" in e for f in ("test_answer_audit_cli.py", "test_v21212.py"))
      and bool(n_ch) and int(n_ch.group(2)) <= n_files, (n_ch and n_ch.group(2), n_files))
check("the entry states the behaviour change, the measured count and that there is no routing round",
      "no routing round" in e and "false for the 10 whose standard errors are not robust" in e
      and "In 33 kinds of result measured" in e and "Now 26 of the 33 say their type and 7 give the neutral note" in e
      and "**Not changed (Backlog):**" in e and "--out FILE" in e and "**Independent review r1 of v2.12.12**" in e
      and "**Independent review r2 of v2.12.12**" in e and "so their note says HC0" in e)
check("the README tells Windows users to use --out", "on Windows use `--out`" in read("README.md"))

# ------------------------------------------------------------------ 2. the skill's text unchanged
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.9")
check("SKILL.md minus the documented pairs of later versions is the v2.12.9 file, byte for byte (this release adds "
      "none)", not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest()
      == "985ab05f05e8074e75f9eb7b8f7b044223c495f3603e55a095bfff20ec817f46", bad)
CHANGED = {"econometrics/scripts/reporting.py", "econometrics/scripts/survival.py",
           "econometrics/scripts/specification.py"}
if reporting.SKILL_VERSION == "2.12.12":
    try:
        ls = subprocess.run(["git", "-C", str(ROOT), "ls-files", "econometrics"], capture_output=True, text=True,
                            timeout=60)
        files = [f for f in ls.stdout.split("\n") if f] if ls.returncode == 0 and ls.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        files = None
    if files is None:
        files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and "results" not in p.parts]
    files = sorted(f for f in files if f not in CHANGED)
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).digest())
    # the reference: the same files at v2.12.11 (72b2b8e), hashed from git, not from this tree
    check("every file of econometrics/ but reporting.py, survival.py and specification.py (174) equals v2.12.11's",
          len(files) == 174 and h.hexdigest() == "b2f3b0c5ea900aa15627da02db5a435a1e96ab995b5185d7686d544223a38045",
          (len(files), h.hexdigest()))
else:
    print("SKIP the econometrics/ tree check: it holds only while 2.12.12 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if sum(ok) == len(ok) else 1)
