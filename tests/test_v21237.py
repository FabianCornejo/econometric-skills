"""v2.12.37: the comment after the script skeleton asks the script to print estimates and intervals with at least 4 decimals, so that the answer,
which rounds them again, does not get the last place wrong. Here: the comment, word for word and in its place; that its example is right; and
that the copy without it, the other arm of the measure, is the reference of v2.12.36.

v2.12.39 put a line after that comment and made one line of the two of the call to run_manifest that follows. The checks here are about the
text as v2.12.37 left it: they read the reference with those two changes undone, each of which has to be there exactly once (or, in
v2.12.37 and v2.12.38, not at all).

Run from the repository root:  python3 tests/test_v21237.py
"""
import hashlib
import json
import re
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
# what the arm injected of L1 and L2 took out in the measure of v2.12.37, kept here: a later measure takes out another text
MANIFEST = ('# ... then load data (or simulate data with the same structure), estimate, diagnose, and end with\n'
            '# reporting.run_manifest(data={"panel": df}, files=[DATA_FILE], seed=SEED, results={"ATT": res["overall"]},\n'
            '#                        study_card="study_card.json", path="manifest.json")\n'
            "# (write the card with reporting.study_card before the first estimate; ")
INJECT = {"file": "references/interpretation-rules.md", "old": "```\n\n" + COMMENT + MANIFEST + LAST[0], "new": "```\n\n" + MANIFEST + LAST[1]}
RULES_V21236 = "250c07f31cfbba4277bb4192c132ebdecdbf0415057f03d18c822d0bad1e4669"
# what v2.12.39 changed in the comment, as (text now, text in v2.12.37)
LATER = (('# one coefficient whose test does not reject: inference.detectable_effect(estimate, se, df=n_clusters - 1, label="lagged price") prints '
          "its interval and the effect it could have detected, in place of (z + z) * se (df is that of the interval you report: n_clusters - 1 "
          "only if se is clustered); the answer gives both numbers\n", ""),
         ('# reporting.run_manifest(data={"panel": df}, files=[DATA_FILE], seed=SEED, results={"ATT": res["overall"]}, '
          'study_card="study_card.json", path="manifest.json")\n',
          '# reporting.run_manifest(data={"panel": df}, files=[DATA_FILE], seed=SEED, results={"ATT": res["overall"]},\n'
          '#                        study_card="study_card.json", path="manifest.json")\n'))


def rules_v21237():
    """The rules file with the changes of LATER undone; unchanged when none of them is there (v2.12.37 and v2.12.38)."""
    text = raw(RULES)
    counts = [text.count(now.encode()) for now, _ in LATER]
    if counts == [0] * len(LATER):
        return text
    if counts != [1] * len(LATER):
        raise ValueError(f"the changes of v2.12.39 are in the reference {counts} times, not once each")
    for now, before in LATER:
        text = text.replace(now.encode(), before.encode())
    return text


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 37)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.37 — ", 1)[1].split("\n## v2.12.36 — ", 1)[0] if "## v2.12.37 — " in cl else ""
try:
    rules, undone = rules_v21237().decode("utf-8"), ""
except ValueError as e:                           # one of the two texts was reworded: a FAIL line below, not a script that stops
    rules, undone = raw(RULES).decode("utf-8"), str(e)
check("version 2.12.37 or later in reporting.py and the marketplace; the v2.12.37 entry of the CHANGELOG exists, before "
      "v2.12.36's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 37) and version(mkt["version"]) >= (2, 12, 37)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.37 — ") < cl.index("## v2.12.36 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- the comment
check("the comment on the decimals to print is in the reference once, word for word, between the end of the script skeleton and the comment "
      "that goes on with the data and the manifest",
      lambda: (undone == "" and rules.count(COMMENT) == 1
               and "(v2.12.17)\n```\n\n" + COMMENT + "# ... then load data (or simulate data with the same structure)" in rules
               and rules.index("Script skeleton for every deliverable") < rules.index(COMMENT) < rules.index("## Rules added in v2.3.1"),
               (undone, rules.count(COMMENT))))


def _example():
    """The three numbers of the example, read from the reference: the value printed with 3 decimals and rounded again to 2, a 5 going up, against
    the value rounded once; printed with 4 decimals and rounded again it agrees with the value rounded once."""
    line = next(x for x in rules.split("\n") if x.startswith("# print every estimate and interval"))
    printed, value, wrong = re.search(r"and ([\d.]+) printed for ([\d.]+) would become ([\d.]+)$", line).groups()
    two = Decimal("0.01")
    once = Decimal(value).quantize(two, ROUND_HALF_UP)
    from3, from4 = (Decimal(f"{float(value):.{d}f}").quantize(two, ROUND_HALF_UP) for d in (3, 4))
    return (f"{float(value):.3f}" == printed and str(from3) == wrong and once == from4 != from3), (printed, value, wrong, once, from3, from4)


check("its example, read from the reference, is right: the value prints with 3 decimals as the comment says, that rounds to the number the comment "
      "says, and the value rounds once to another, as what is printed with 4 decimals does", _example)

# ---------------------------------------------------------------------------------- the copy without the comment
def _copy(crlf=False):
    """The rules file of the copy the arm injected gives a session, made from the plugin's folder as it is or checked out with CRLF."""
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "src"
        (src / "references").mkdir(parents=True)
        text = rules_v21237()
        (src / "references" / "interpretation-rules.md").write_bytes(text.replace(b"\n", b"\r\n") if crlf else text)
        ue.write_injected_copy(src, Path(t) / "dst", INJECT)
        return (Path(t) / "dst" / "references" / "interpretation-rules.md").read_bytes()


def _without():
    a, b, now = _copy(), _copy(True), rules_v21237()
    return (a == now.replace(COMMENT.encode(), b"").replace(LAST[0].encode(), LAST[1].encode()) and now.count(LAST[0].encode()) == 1
            and now.count(b"\n") == a.count(b"\n") and b == a.replace(b"\n", b"\r\n") and COMMENT.encode() not in a), len(a)


check("the arm injected of the measure takes the comment out of the reference, puts the last line of the next one back in two, and changes "
      "nothing else, from a file in LF or in CRLF; the reference has as many lines with it as without it", _without)

if CURRENT:
    cases = ue.load_cases()
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.37; L1 and L2 run with the comment and without it, "
          "and the text they take out is the one above",
          lambda: (mkt["version"] == "2.12.37" and cl.split("\n## ", 2)[1].startswith("v2.12.37 — ")
                   and all(cases[c]["inject"] == INJECT and ue.case_arms(cases[c]) == ["skill", "injected"] for c in ("L1", "L2"))))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    def _package():
        h = hashlib.sha256()
        for f in files:
            data = raw(f).replace(b'SKILL_VERSION = "2.12.37"', b'SKILL_VERSION = "2.12.36"') if f == REP else _copy() if f == RULES else raw(f)
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            packed = z.read(RULES).replace(b"\r\n", b"\n")
        return (len(files) == 66 and h.hexdigest() == "5e6437093320d45f730b2b518f9dc1c9ae59b3e3d4e78d511526ef5995d2ae7e" and hashlib.sha256(_copy()).hexdigest() == RULES_V21236
                and packed == raw(RULES)), (len(files), h.hexdigest(), hashlib.sha256(_copy()).hexdigest(), packed == raw(RULES))

    check("the package is that of v2.12.36 but for the version number and that comment: the 66 files of the scripts, the references, SKILL.md, "
          "the entry points, the hooks and the agents, with those two undone, have the SHA-256 of that release (of all of them, and the rules "
          "file its own); the comment is in the packed file", _package)
else:
    print("SKIP the three places and the files of v2.12.36: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
