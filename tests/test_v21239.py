"""v2.12.39: a comment after the script skeleton that sends a test that does not reject to inference.detectable_effect, the function of
v2.12.38 (tests/test_inference.py). Here: the comment, word for word and in its place; that the call it shows runs as written and prints
what the comment says; that the reference has as many lines as before; that the copy without the comment, the other arm of the measure,
is the reference of v2.12.38; and that nothing else of the package changed but the version number.

Run from the repository root:  python3 tests/test_v21239.py
"""
import contextlib
import hashlib
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401
import inference  # noqa: E402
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
DECIMALS = ('# print every estimate and interval with at least 4 decimals, percentages too (tab.round(4), f"{x:.4f}"): the answer rounds them '
            "again, and 2.175 printed for 2.1746 would become 2.18\n")
COMMENT = ('# a test that does not reject: inference.detectable_effect(estimate, se, df=n_clusters - 1, label="lagged price") prints its '
           "interval and the effect it could have detected; the answer gives both numbers\n")
THEN = "# ... then load data (or simulate data with the same structure), estimate, diagnose, and end with\n"
# the call to run_manifest, which was two lines: the comment has as many lines as before, so that a session that reads the 45 lines after
# the title still reads the rules that come next
ONE = ('# reporting.run_manifest(data={"panel": df}, files=[DATA_FILE], seed=SEED, results={"ATT": res["overall"]}, '
       'study_card="study_card.json", path="manifest.json")\n')
TWO = ('# reporting.run_manifest(data={"panel": df}, files=[DATA_FILE], seed=SEED, results={"ATT": res["overall"]},\n'
       '#                        study_card="study_card.json", path="manifest.json")\n')
CARD = ("# (write the card with reporting.study_card before the first estimate; DATA_FILE is the file the data came from; with data simulated "
        "in the script, simulated=True instead of files=)\n")
# what the arm injected of L1 and L2 takes out in the measure of v2.12.39, kept here: a later measure takes out another text
INJECT = {"file": "references/interpretation-rules.md", "old": "```\n\n" + DECIMALS + COMMENT + THEN + ONE + CARD,
          "new": "```\n\n" + DECIMALS + THEN + TWO + CARD}
TITLE = "Script skeleton for every deliverable"
RULES_V21238 = "0ce9fd2f729f9a738afa012f06d6f34c21461d69ebddc4851e853b8865fc27c5"
PACKAGE_V21238 = "99e4c36ade5863733c0c8d6c5d80461dd42bf3aee62918e77da2830eac18dacc"
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 39)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.39 — ", 1)[1].split("\n## v2.12.38 — ", 1)[0] if "## v2.12.39 — " in cl else ""
rules = raw(RULES).decode("utf-8")
check("version 2.12.39 or later in reporting.py and the marketplace; the v2.12.39 entry of the CHANGELOG exists, before v2.12.38's, with "
      "no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 39) and version(mkt["version"]) >= (2, 12, 39)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.39 — ") < cl.index("## v2.12.38 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- the comment
check("the comment on a test that does not reject is in the reference once, word for word, between the comment on the decimals to print and "
      "the one that goes on with the data and the manifest, after the script skeleton",
      lambda: (rules.count(COMMENT) == 1 and "(v2.12.17)\n```\n\n" + DECIMALS + COMMENT + THEN + ONE + CARD + "\nTo run it in your own" in rules
               and rules.index(TITLE) < rules.index(COMMENT) < rules.index("## Rules added in v2.3.1"), rules.count(COMMENT)))


def _call(estimate):
    """The call the comment shows, read from the reference and run as written with a coefficient, its standard error and 60 clusters."""
    call = re.search(r"# a test that does not reject: (inference\.detectable_effect\(.*?\)) prints its interval", rules).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = eval(call, {"inference": inference, "estimate": estimate, "se": 0.0666, "n_clusters": 60})  # noqa: S307
    return res, out.getvalue()


def _call_runs():
    res, text = _call(-0.0302)
    return (res["df"] == 59.0 and res["estimand"] == "lagged price" and not res["rejects"] and "95% CI [-0.16347, 0.1031]" in text
            and "would detect an effect of 0.1897 or more" in text and "lagged price: -0.0302" in text), text


check("the call the comment shows runs as written (estimate, se, df=n_clusters - 1, label=) and prints what the comment says: the interval "
      "and the effect the test could have detected", _call_runs)


# ---------------------------------------------------------------------------------- the copy without the comment
def _copy(crlf=False):
    """The rules file of the copy the arm injected gives a session, made from the plugin's folder as it is or checked out with CRLF."""
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "src"
        (src / "references").mkdir(parents=True)
        text = raw(RULES)
        (src / "references" / "interpretation-rules.md").write_bytes(text.replace(b"\n", b"\r\n") if crlf else text)
        ue.write_injected_copy(src, Path(t) / "dst", INJECT)
        return (Path(t) / "dst" / "references" / "interpretation-rules.md").read_bytes()


def _without():
    a, b, now = _copy(), _copy(True), raw(RULES)
    return (a == now.replace(COMMENT.encode(), b"").replace(ONE.encode(), TWO.encode()) and now.count(ONE.encode()) == 1
            and now.count(b"\n") == a.count(b"\n") and b == a.replace(b"\n", b"\r\n") and COMMENT.encode() not in a
            and b"detectable_effect" not in a), len(a)


check("the arm injected of the measure takes the comment out of the reference, puts the call to run_manifest back in two lines, and changes "
      "nothing else, from a file in LF or in CRLF; the reference has as many lines with it as without it, and without it does not name the "
      "function", _without)

if CURRENT:
    cases = ue.load_cases()
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.39; L1 and L2 run with the comment and without it, "
          "and the text they take out is the one above",
          lambda: (mkt["version"] == "2.12.39" and cl.split("\n## ", 2)[1].startswith("v2.12.39 — ")
                   and all(cases[c]["inject"] == INJECT and ue.case_arms(cases[c]) == ["skill", "injected"] for c in ("L1", "L2"))))
    check("the copy without the comment is the reference of v2.12.38, byte for byte (its SHA-256)",
          lambda: (hashlib.sha256(_copy()).hexdigest() == RULES_V21238, hashlib.sha256(_copy()).hexdigest()))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    def _package():
        """Every file of the package with the two changes undone: the version number and the comment (the copy above)."""
        h = hashlib.sha256()
        for f in files:
            data = (raw(f).replace(b'SKILL_VERSION = "2.12.39"', b'SKILL_VERSION = "2.12.38"') if f == REP else _copy() if f == RULES
                    else raw(f))
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            same = all(z.read(f).replace(b"\r\n", b"\n") == raw(f) for f in (RULES, REP))
        return (len(files) == 66 and h.hexdigest() == PACKAGE_V21238 and same), (len(files), h.hexdigest(), same)

    check("the package is that of v2.12.38 but for the version number and that comment: the 66 files of the scripts, the references, SKILL.md, "
          "the entry points, the hooks and the agents, with the two undone, have the SHA-256 of that release; the two files are in the "
          "packed skill as they are here", _package)
else:
    print("SKIP the texts and the files of v2.12.38: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
