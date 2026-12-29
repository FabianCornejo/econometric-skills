"""v2.12.38: inference.detectable_effect and the comment after the script skeleton that sends a test that does not reject to it. The
function has its own file (tests/test_inference.py). Here: the comment, word for word and in its place; that the call it shows runs as
written; that the reference has as many lines as before; that the copy without the comment, the other arm of the measure, is the
reference of v2.12.37; and what else of the package changed, file by file.

Run from the repository root:  python3 tests/test_v21238.py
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


REP, RULES, INF, FOUND, TEACH = ("econometrics/scripts/reporting.py", "econometrics/references/interpretation-rules.md",
                                 "econometrics/scripts/inference.py", "econometrics/references/statistics-foundations.md",
                                 "econometrics/references/teaching.md")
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
# what the arm injected of L1 and L2 takes out in the measure of v2.12.38, kept here: a later measure takes out another text
INJECT = {"file": "references/interpretation-rules.md", "old": "```\n\n" + DECIMALS + COMMENT + THEN + ONE + CARD,
          "new": "```\n\n" + DECIMALS + THEN + TWO + CARD}
SENTENCE = (" For a coefficient already estimated, `inference.detectable_effect(estimate, se, df)` prints the interval and that effect in "
            "one call (v2.12.38).")
RULES_V21237 = "0ce9fd2f729f9a738afa012f06d6f34c21461d69ebddc4851e853b8865fc27c5"
FOUND_V21237 = "9ef90d79d870accb8a276b3d658a5a954e6907c7185a0651f04fffc4a863e0e1"
# the map of topics of teaching.md lists every public function of inference.py (tests/test_curriculum_map.py)
MAP = "`inference.n_for_power`, `inference.detectable_effect`, `simulation.power_mde` |"
MAP_V21237 = "`inference.n_for_power`, `simulation.power_mde` |"
TEACH_V21237 = "d1361f28fdc98157b3640f8e6d371ff98d1fac4bfd88ee33ee89d57283036ebd"
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 38)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.38 — ", 1)[1].split("\n## v2.12.37 — ", 1)[0] if "## v2.12.38 — " in cl else ""
rules = raw(RULES).decode("utf-8")
check("version 2.12.38 or later in reporting.py and the marketplace; the v2.12.38 entry of the CHANGELOG exists, before v2.12.37's, with "
      "no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 38) and version(mkt["version"]) >= (2, 12, 38)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.38 — ") < cl.index("## v2.12.37 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- the comment
check("the comment on a test that does not reject is in the reference once, word for word, between the comment on the decimals to print and "
      "the one that goes on with the data and the manifest, after the script skeleton",
      lambda: (rules.count(COMMENT) == 1 and "(v2.12.17)\n```\n\n" + DECIMALS + COMMENT + THEN + ONE + CARD + "\nTo run it in your own" in rules
               and rules.index("Script skeleton for every deliverable") < rules.index(COMMENT) < rules.index("## Rules added in v2.3.1"),
               rules.count(COMMENT)))


def _call_runs():
    """The call the comment shows, run as written with a coefficient, its standard error and a number of clusters: it prints the interval and
    the detectable effect, as the comment says."""
    call = re.search(r"# a test that does not reject: (inference\.detectable_effect\(.*?\)) prints its interval", COMMENT).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = eval(call, {"inference": inference, "estimate": -0.0302, "se": 0.0666, "n_clusters": 60})  # noqa: S307
    text = out.getvalue()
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
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.38; L1 and L2 run with the comment and without it, "
          "and the text they take out is the one above",
          lambda: (mkt["version"] == "2.12.38" and cl.split("\n## ", 2)[1].startswith("v2.12.38 — ")
                   and all(cases[c]["inject"] == INJECT and ue.case_arms(cases[c]) == ["skill", "injected"] for c in ("L1", "L2"))))
    check("the copy without the comment is the reference of v2.12.37, byte for byte (its SHA-256)",
          lambda: (hashlib.sha256(_copy()).hexdigest() == RULES_V21237, hashlib.sha256(_copy()).hexdigest()))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    def _package():
        """Every file of the package but inference.py, with the four other changes undone: the version number, the comment (the copy
        above), the sentence of statistics-foundations.md and the function's name in the map of teaching.md."""
        h = hashlib.sha256()
        for f in files:
            if f == INF:
                continue
            data = (raw(f).replace(b'SKILL_VERSION = "2.12.38"', b'SKILL_VERSION = "2.12.37"') if f == REP else _copy() if f == RULES
                    else raw(f).replace(SENTENCE.encode(), b"") if f == FOUND
                    else raw(f).replace(MAP.encode(), MAP_V21237.encode()) if f == TEACH else raw(f))
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            packed = z.read(RULES).replace(b"\r\n", b"\n"), z.read(INF).replace(b"\r\n", b"\n")
        return (len(files) == 66 and h.hexdigest() == "7f1840ad9c1e7c762d06e3c6818b9de40560804301e7116217bbc0fd38306d64" and raw(FOUND).count(SENTENCE.encode()) == 1
                and hashlib.sha256(raw(FOUND).replace(SENTENCE.encode(), b"")).hexdigest() == FOUND_V21237
                and raw(TEACH).count(MAP.encode()) == 1
                and hashlib.sha256(raw(TEACH).replace(MAP.encode(), MAP_V21237.encode())).hexdigest() == TEACH_V21237
                and packed == (raw(RULES), raw(INF))), (len(files), h.hexdigest(), packed == (raw(RULES), raw(INF)))

    check("the package is that of v2.12.37 but for five things: the version number, that comment, one sentence of statistics-foundations.md "
          "and one entry of the map of teaching.md that name the function, and inference.py. The 65 other files of the scripts, the "
          "references, SKILL.md, the entry points, the hooks and the agents, with the first four undone, have the SHA-256 of that release; "
          "the comment and the function are in the packed files", _package)

    def _inference_only_adds():
        """inference.py against v2.12.37's, kept here as the SHA-256 of what is left when the pieces this release added are taken out:
        the function and its integral, two lines of the module's list, the import of optimize and special, and the helper of the version."""
        src = raw(INF).decode("utf-8")
        a, b = src.index("\n\n_DET_X, _DET_W = "), src.index("\n\ndef adjust_pvalues(")
        old = src[:a] + src[b:]
        for now, before in (("from scipy import optimize, special, stats\n", "from scipy import stats\n"),
                            ("    detectable_effect(estimate, se, df=None)  after a test that does not reject: the interval and the smallest effect\n"
                             "                                              that test would detect with 80% power, from the estimate and its SE\n", ""),
                            ("def _skill_version():\n    from reporting import SKILL_VERSION\n    return SKILL_VERSION\n\n\n", "")):
            if old.count(now) != 1:
                return False, now
            old = old.replace(now, before)
        return hashlib.sha256(old.encode()).hexdigest() == "29d9c1581a1738b1e6b84ba4059c57ffcaee6d2636c688fea7a14c34479bb6e5", hashlib.sha256(old.encode()).hexdigest()

    check("inference.py only gained: with the function, its integral, its two lines in the module's list, the import and the version helper "
          "taken out, it is the file of v2.12.37 (SHA-256)", _inference_only_adds)
else:
    print("SKIP the three places and the files of v2.12.37: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
