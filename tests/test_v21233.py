"""v2.12.33: the version and what did not change: the release's own checks. The printing is tested in
tests/test_ties.py and the auditor in tests/test_answer_audit.py.

Run from the repository root:  python3 tests/test_v21233.py
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import _ties  # noqa: E402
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


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 33)
mk = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.33 — ", 1)[1].split("\n## v2.12.32 — ", 1)[0] if "## v2.12.33 — " in cl else ""
check("version 2.12.33 or later in reporting.py and the marketplace; the v2.12.33 entry of the CHANGELOG exists, before "
      "v2.12.32's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 33) and version(mk["version"]) >= (2, 12, 33)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.33 — ") < cl.index("## v2.12.32 — "),
      (reporting.SKILL_VERSION, mk["version"], "@@" in entry))
check("the default of digits in regression_table is None, and the docstring says what None and digits=3 print",
      lambda: inspect.signature(reporting.regression_table).parameters["digits"].default is None
      and "None (default, v2.12.33): 3, and the digits that show the" in reporting.regression_table.__doc__
      and " ".join(("A number given here (digits=3) keeps that many in every coefficient and standard error, and R-squared then "
                "has 3.").split()) in " ".join(reporting.regression_table.__doc__.split()))
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.33",
          lambda: mk["version"] == "2.12.33" and cl.split("\n## ", 2)[1].startswith("v2.12.33 — "))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    changed = {f"econometrics/scripts/{n}.py" for n in ("_ties", "inference", "reporting")}
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})
    h = hashlib.sha256()
    for f in [f for f in files if f not in changed]:
        h.update(f.encode() + b"\0" + hashlib.sha256(raw(f)).digest())
    check("only _ties.py (new), inference.py and reporting.py changed: the other 63 files of the scripts, the references, "
          "SKILL.md, the entry points, the hooks and the agents are those of v2.12.32 (SHA-256 of all of them)",
          len(files) == 66 and changed <= set(files) and h.hexdigest() == "896281a0c53dd2b998dd9ba58b5cab005f35d84afbc72dbdcf23477c7df2f76d", (len(files), h.hexdigest()))
    facts = ("0.7575 prints as 0.75751 and 0.725 as 0.7248", "at most four", "RESP-18 stays open",
             "both limits of the Wilson interval of 153 in 225")
    check("the facts of the CHANGELOG entry that the code fixes: the two examples, the four digits, the request R1",
          lambda: all(x in entry for x in facts) and (_ties.fixed(0.757506, 4), _ties.fixed(0.72482, 3), _ties.MAX_MORE)
          == ("0.75751", "0.7248", 4), [x for x in facts if x not in entry])
else:
    print("SKIP the three places, the files of v2.12.32 and the facts of the entry: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
