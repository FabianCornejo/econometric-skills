"""v2.12.39: a comment after the script skeleton that sends a coefficient whose test does not reject to inference.detectable_effect, the
function of v2.12.38 (tests/test_inference.py). Here: the comment, word for word and in its place; that the call it shows runs as written
and prints what the comment says; that the reference has as many lines as before; that the copy without the comment, the other arm of the
measure, is the reference of v2.12.38; and that nothing else of the package changed but the version number and max_n in
inference.n_for_power (a search that did not end when max_n was not a whole number) and the sentence on df in the docstring of
inference.detectable_effect; the checks of both are in tests/test_inference.py.

Run from the repository root:  python3 tests/test_v21239.py
"""
import contextlib
import hashlib
import io
import json
import re
import statistics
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
INF = "econometrics/scripts/inference.py"
DECIMALS = ('# print every estimate and interval with at least 4 decimals, percentages too (tab.round(4), f"{x:.4f}"): the answer rounds them '
            "again, and 2.175 printed for 2.1746 would become 2.18\n")
COMMENT = ('# one coefficient whose test does not reject: inference.detectable_effect(estimate, se, df=n_clusters - 1, label="lagged price") prints '
           "its interval and the effect it could have detected, in place of (z + z) * se (df is that of the interval you report: n_clusters - 1 "
           "only if se is clustered); the answer gives both numbers\n")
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


def _below(clusters):
    """How far (z + z) * se is below the exact detectable effect, in percent of the exact one, with one decimal."""
    z = statistics.NormalDist().inv_cdf
    return f"{100 * (1 - (z(0.975) + z(0.8)) / inference.detectable_effect(0.0, 1.0, df=clusters - 1, show=False)['detectable']):.1f}"


check("version 2.12.39 or later in reporting.py and the marketplace; the v2.12.39 entry of the CHANGELOG exists, before v2.12.38's, with "
      "no placeholder left in it; the distances it gives between the usual formula and the exact effect are the function's (60, 20 and 5 clusters)",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 39) and version(mkt["version"]) >= (2, 12, 39)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.39 — ") < cl.index("## v2.12.38 — ")
               and "which is {}% below the exact effect with 60 clusters, {}% with 20 and {}% with 5;".format(*(_below(g) for g in (60, 20, 5))) in entry,
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- the comment
check("the comment on a coefficient whose test does not reject is in the reference once, word for word, between the comment on the decimals to print and "
      "the one that goes on with the data and the manifest, after the script skeleton",
      lambda: (rules.count(COMMENT) == 1 and "(v2.12.17)\n```\n\n" + DECIMALS + COMMENT + THEN + ONE + CARD + "\nTo run it in your own" in rules
               and rules.index(TITLE) < rules.index(COMMENT) < rules.index("## Rules added in v2.3.1"), rules.count(COMMENT)))


def _call(estimate):
    """The call the comment shows, read from the reference and run as written with a coefficient, its standard error and 60 clusters."""
    call = re.search(r"# one coefficient whose test does not reject: (inference\.detectable_effect\(.*?\)) prints its interval", rules).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = eval(call, {"inference": inference, "estimate": estimate, "se": 0.0666, "n_clusters": 60})  # noqa: S307
    return res, out.getvalue()


def _call_runs():
    res, text = _call(-0.0302)
    usual = (1.959963984540054 + 0.8416212335729143) * 0.0666                       # (z + z) * se, which the comment says it replaces
    return (res["df"] == 59.0 and res["estimand"] == "lagged price" and not res["rejects"] and "95% CI [-0.16347, 0.1031]" in text
            and "would detect an effect of 0.1897 or more" in text and "lagged price: -0.0302" in text
            and abs(res["detectable"] / usual - 1.0166) < 1e-4), (text, res["detectable"] / usual)


def _df_of_the_interval():
    """Why the comment says where df comes from: 100 observations in 5 groups, a standard error that is not clustered, t = 2.4."""
    own, clusters = (inference.detectable_effect(0.24, 0.1, df=d, show=False) for d in (98, 4))
    said = "(df is that of the interval you report: n_clusters - 1 only if se is clustered)" in rules
    return (said and own["rejects"] and round(own["p"], 4) == 0.0183 and not clusters["rejects"] and round(clusters["p"], 4) == 0.0744), (said, own["p"], clusters["p"])


check("the call the comment shows runs as written (estimate, se, df=n_clusters - 1, label=) and prints what the comment says: the interval "
      "and the effect the test could have detected, 1.66% above (z + z) * se with 60 clusters", _call_runs)
check("the reference says that df is that of the interval reported, and why: with a standard error that is not clustered, the 4 of 5 groups in place of the 98 of the residuals "
      "takes the same statistic from p 0.0183 to 0.0744, across the level", _df_of_the_interval)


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
            and now.count(b"\n") == a.count(b"\n") and b == a.replace(b"\n", b"\r\n") and COMMENT.encode() not in a), len(a)


check("the arm injected of the measure takes the comment out of the reference, puts the call to run_manifest back in two lines, and changes "
      "nothing else, from a file in LF or in CRLF; the reference has as many lines with it as without it", _without)

if CURRENT:
    cases = ue.load_cases()
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.39; L1 and L2 run with the comment and without it, "
          "and the text they take out is the one above",
          lambda: (mkt["version"] == "2.12.39" and cl.split("\n## ", 2)[1].startswith("v2.12.39 — ")
                   and all(cases[c]["inject"] == INJECT and ue.case_arms(cases[c]) == ["skill", "injected"] for c in ("L1", "L2"))))
    check("the copy without the comment is the reference of v2.12.38, byte for byte (its SHA-256), and does not name the function",
          lambda: (hashlib.sha256(_copy()).hexdigest() == RULES_V21238 and b"detectable_effect" not in _copy(), hashlib.sha256(_copy()).hexdigest()))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    # what changed in inference.py, as (text now, text in v2.12.38): df in the docstring of detectable_effect, max_n in n_for_power
    later = (("""with a standard error clustered in G groups, G - 1; clustered in
    two ways, the smaller of the two numbers of groups, minus 1 (60 stores and 24 months: 23); with a classical one, the
    residual degrees of freedom; None (or inf) when the fit's own interval uses the normal. Use the reference of the
    interval you report, so that the two agree. An interval from bootstrap percentiles has no df: report that interval,
    and take from here only the detectable effect.
""",
              """with a standard error clustered in G groups, G - 1; with a
    classical one, the residual degrees of freedom; None (or inf) when the fit's own interval uses the normal. Use the
    reference of the interval you report, so that the two agree.
"""),
             ("""The search goes up to max_n, included (v2.12.38: it used to stop at the last power of 2 below it), and a
    fraction in max_n is dropped (v2.12.39: in v2.12.38 the search could not end with one); a ValueError says so
    when no n up to max_n reaches the power, or when max_n is below 2.""",
              """The search goes up to max_n, included (v2.12.38: it used to stop at the last power of 2 below it); a
    ValueError says so when no n up to max_n reaches the power."""),
             ("""    if not max_n >= 2:                            # a NaN too
        raise ValueError(f"max_n must be 2 or more (the search starts at n = 2), not {max_n}")
    max_n = max_n if max_n == np.inf else int(max_n)              # 85.9 is up to 85: the bisection needs integers
""", ""))

    def _inference():
        text = raw(INF)
        for now, before in later:
            text = text.replace(now.encode(), before.encode()) if text.count(now.encode()) == 1 else b"not there once"
        return text

    def _package():
        """Every file of the package with the changes undone: the version number, the comment (the copy above) and those of inference.py."""
        h = hashlib.sha256()
        for f in files:
            data = (raw(f).replace(b'SKILL_VERSION = "2.12.39"', b'SKILL_VERSION = "2.12.38"') if f == REP else _copy() if f == RULES
                    else _inference() if f == INF else raw(f))
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            same = all(z.read(f).replace(b"\r\n", b"\n") == raw(f) for f in (RULES, REP, INF))
        return (len(files) == 66 and h.hexdigest() == PACKAGE_V21238 and same), (len(files), h.hexdigest(), same)

    check("the package is that of v2.12.38 but for the version number, that comment, max_n in n_for_power and the sentence on df in the docstring "
          "of detectable_effect: the 66 files of the scripts, the references, SKILL.md, the entry points, the hooks and the "
          "agents, with these undone, have the SHA-256 of that release; the three files are in the packed skill as they are here", _package)
else:
    print("SKIP the texts and the files of v2.12.38: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
