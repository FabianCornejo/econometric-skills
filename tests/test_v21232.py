"""v2.12.32: the version and what did not change: the release's own checks. The harness is tested in
tests/test_usage_evals.py and the downloads in tests/test_data_files.py.

Run from the repository root:  python3 tests/test_v21232.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def raw(rel):
    p = ROOT / rel
    return p.read_bytes().replace(b"\r\n", b"\n") if p.is_file() else b""


def version(v):
    return tuple(int(x) for x in v.split("."))


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 32)
mk = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.32 — ", 1)[1].split("\n## v2.12.31 — ", 1)[0] if "## v2.12.32 — " in cl else ""
check("version 2.12.32 or later in reporting.py and the marketplace; the v2.12.32 entry of the CHANGELOG exists, before "
      "v2.12.31's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 32) and version(mk["version"]) >= (2, 12, 32)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.32 — ") < cl.index("## v2.12.31 — "),
      (reporting.SKILL_VERSION, mk["version"], "@@" in entry))
if CURRENT:
    import data_files
    import usage_evals as ue
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.32",
          lambda: mk["version"] == "2.12.32" and cl.split("\n## ", 2)[1].startswith("v2.12.32 — "))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted([p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts] + ["econometrics/SKILL.md"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + hashlib.sha256(re.sub(rb'SKILL_VERSION = "[\d.]+"', b'SKILL_VERSION = "@"', raw(f))).digest())
    check("no function, reference or instruction changed: the 65 files of the scripts, the references, SKILL.md, the entry "
          "points, the hooks and the agents are those of v2.12.31, but for the version number (SHA-256 of all of them)",
          len(files) == 65 and h.hexdigest() == "acd981067cbeca6e28d804c43fe7ebfb734089af7e48b0eb74fe8152ec1f6b84",
          (len(files), h.hexdigest()))
    lic = {n: hashlib.sha256(raw(n)).hexdigest() for n in ("LICENSE", "THIRD_PARTY_NOTICES.md")}
    check("the licence and the third-party notice are the files of v2.12.31 (SHA-256), and the marketplace names the licence",
          lic == {"LICENSE": "e2361f52ad5be22b937a6e983c824a534c5cffa454b6c34af2f8ce0c2cdf7c1a",
                  "THIRD_PARTY_NOTICES.md": "4024fd83e6c6c62e3cb553e3a51a251eb4fcc14fd7af82cb4a0a2d433348fce4"}
          and mk["license"] == "LicenseRef-PolyForm-Strict-1.0.0", (lic, mk["license"]))
    check("the facts of the CHANGELOG entry that the code fixes: the exit code of another model, the version of the graders, five "
          "files with two sources each",
          lambda: f"stops the round with the exit code {ue.EXIT_MODEL}." in entry and ue.GRADER == "2.12.32"
          and "Each of the five files" in entry and [len(f["urls"]) for f in data_files.FILES.values()] == [2] * 5)
else:
    print("SKIP the three places, the files of v2.12.31, the licence and the facts of the entry: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
