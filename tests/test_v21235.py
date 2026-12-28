"""v2.12.35: the usage harness records which copy of the skill each process of a session loads; the package is that of
v2.12.34 but for the version number. The record is tested in tests/test_which_copy_ran.py.

Run from the repository root:  python3 tests/test_v21235.py
"""
import hashlib
import json
import sys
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


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 35)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.35 — ", 1)[1].split("\n## v2.12.34 — ", 1)[0] if "## v2.12.35 — " in cl else ""
check("version 2.12.35 or later in reporting.py and the marketplace; the v2.12.35 entry of the CHANGELOG exists, before "
      "v2.12.34's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 35) and version(mkt["version"]) >= (2, 12, 35)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.35 — ") < cl.index("## v2.12.34 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.35, and so does the version of the graders",
          lambda: mkt["version"] == "2.12.35" and cl.split("\n## ", 2)[1].startswith("v2.12.35 — ") and ue.GRADER == "2.12.35")
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})
    h = hashlib.sha256()
    for f in files:
        data = raw(f)
        if f == "econometrics/scripts/reporting.py":
            data = data.replace(b'SKILL_VERSION = "2.12.35"', b'SKILL_VERSION = "2.12.34"')
        h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
    with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
        packed = [n for n in z.namelist() if "sitecustomize" in n or "copy_record" in n]
    check("the package is that of v2.12.34 but for the version number: the 66 files of the scripts, the references, SKILL.md, the "
          "entry points, the hooks and the agents have the SHA-256 of that release (of all of them), and the recorder is not packed",
          (len(files) == 66 and h.hexdigest() == "7bd5c8b8035bb6c80e35b527abbe8df411498d7009ed6b3c0492cd94f8a92164" and packed == [], (len(files), h.hexdigest(), packed)))
else:
    print("SKIP the three places and the files of v2.12.34: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
