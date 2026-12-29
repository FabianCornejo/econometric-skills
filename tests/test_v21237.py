"""v2.12.37: the comment after the script skeleton asks the script to print estimates and intervals with at least 4 decimals, so that the answer,
which rounds them again, does not get the last place wrong. Here: the comment, word for word and in its place; that its example is right; and
that the copy without it, the other arm of the measure, is the reference of v2.12.36.

Run from the repository root:  python3 tests/test_v21237.py
"""
import hashlib
import json
import sys
import tempfile
import zipfile
from decimal import ROUND_HALF_UP, Decimal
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


REP, RULES = "econometrics/scripts/reporting.py", "econometrics/references/interpretation-rules.md"
COMMENT = ('# print every estimate and interval with at least 4 decimals, percentages too (tab.round(4), f"{x:.4f}"): the answer rounds them '
           "again, and 2.175 printed for 2.1746 would become 2.18\n")
# the last line of the comment on the manifest, which was two: the comment has as many lines as before, so that a session that reads the 45
# lines after the title still reads the rules that come next
LAST = ("DATA_FILE is the file the data came from; with data simulated in the script, simulated=True instead of files=)\n",
        "DATA_FILE is the file the data came from;\n#  with data simulated in the script, simulated=True instead of files=)\n")
RULES_V21236 = "250c07f31cfbba4277bb4192c132ebdecdbf0415057f03d18c822d0bad1e4669"
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 37)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.37 — ", 1)[1].split("\n## v2.12.36 — ", 1)[0] if "## v2.12.37 — " in cl else ""
rules = raw(RULES).decode("utf-8")
check("version 2.12.37 or later in reporting.py and the marketplace; the v2.12.37 entry of the CHANGELOG exists, before "
      "v2.12.36's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 37) and version(mkt["version"]) >= (2, 12, 37)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.37 — ") < cl.index("## v2.12.36 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- the comment
check("the comment on the decimals to print is in the reference once, word for word, between the end of the script skeleton and the comment "
      "that goes on with the data and the manifest",
      lambda: (rules.count(COMMENT) == 1 and rules.count("at least 4 decimals") == 1
               and "(v2.12.17)\n```\n\n" + COMMENT + "# ... then load data (or simulate data with the same structure)" in rules
               and rules.index("Script skeleton for every deliverable") < rules.index(COMMENT) < rules.index("## Rules added in v2.3.1"),
               (rules.count(COMMENT), rules.count("at least 4 decimals"))))


def _example():
    """2.1746 printed with 3 decimals and rounded again to 2, a 5 going up, against the value rounded once; with 4 decimals they agree."""
    two = Decimal("0.01")
    once = Decimal("2.1746").quantize(two, ROUND_HALF_UP)
    from3, from4 = (Decimal(f"{2.1746:.{d}f}").quantize(two, ROUND_HALF_UP) for d in (3, 4))
    return (f"{2.1746:.3f}" == "2.175" and str(from3) == "2.18" and once == from4 == Decimal("2.17")), (once, from3, from4)


check("its example is right: 2.1746 prints as 2.175 with 3 decimals, which rounds to 2.18, and the value rounds to 2.17, as what is printed "
      "with 4 decimals does", _example)

# ---------------------------------------------------------------------------------- the copy without the comment
cases = ue.load_cases()


def _copy(case, crlf=False):
    """The rules file of the copy the arm injected gives a session, made from the plugin's folder as it is or checked out with CRLF."""
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "src"
        (src / "references").mkdir(parents=True)
        text = raw(RULES)
        (src / "references" / "interpretation-rules.md").write_bytes(text.replace(b"\n", b"\r\n") if crlf else text)
        ue.write_injected_copy(src, Path(t) / "dst", cases[case]["inject"])
        return (Path(t) / "dst" / "references" / "interpretation-rules.md").read_bytes()


def _without():
    a, b = [_copy(c) for c in ("L1", "L2")], [_copy(c, True) for c in ("L1", "L2")]
    now = raw(RULES)
    return (a[0] == a[1] == now.replace(COMMENT.encode(), b"").replace(LAST[0].encode(), LAST[1].encode()) and now.count(LAST[0].encode()) == 1
            and now.count(b"\n") == a[0].count(b"\n") and b[0] == b[1] == a[0].replace(b"\n", b"\r\n")
            and COMMENT.encode() not in a[0] and ue.case_arms(cases["L1"]) == ue.case_arms(cases["L2"]) == ["skill", "injected"]), len(a[0])


check("the arm injected of L1 and L2 takes the comment out of the reference, puts the last line of the next one back in two, and changes "
      "nothing else, from a file in LF or in CRLF, and the same in the two requests; the reference has as many lines with it as without it", _without)

if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.37",
          lambda: mkt["version"] == "2.12.37" and cl.split("\n## ", 2)[1].startswith("v2.12.37 — "))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    def _package():
        h = hashlib.sha256()
        for f in files:
            data = raw(f).replace(b'SKILL_VERSION = "2.12.37"', b'SKILL_VERSION = "2.12.36"') if f == REP else _copy("L1") if f == RULES else raw(f)
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            packed = z.read(RULES).replace(b"\r\n", b"\n")
        return (len(files) == 66 and h.hexdigest() == "5e6437093320d45f730b2b518f9dc1c9ae59b3e3d4e78d511526ef5995d2ae7e" and hashlib.sha256(_copy("L1")).hexdigest() == RULES_V21236
                and packed == raw(RULES)), (len(files), h.hexdigest(), hashlib.sha256(_copy("L1")).hexdigest(), packed == raw(RULES))

    check("the package is that of v2.12.36 but for the version number and that comment: the 66 files of the scripts, the references, SKILL.md, "
          "the entry points, the hooks and the agents, with those two undone, have the SHA-256 of that release (of all of them, and the rules "
          "file its own); the comment is in the packed file", _package)
else:
    print("SKIP the three places and the files of v2.12.36: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
