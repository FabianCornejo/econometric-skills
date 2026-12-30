"""v2.12.38: inference.detectable_effect, and power_curve without scipy's noncentral t. The functions have their own file
(tests/test_inference.py). Here: where the package names the new one (the list at the top of inference.py, one sentence of
statistics-foundations.md, one entry of the map of teaching.md); that the call the sentence shows runs as written; and that nothing else
of the package changed: interpretation-rules.md and SKILL.md are those of v2.12.37, so the script skeleton and section 4 do not send to
the function yet. A comment after the skeleton that does is left for the next release, to be measured with the function already in the
installed plugin (CHANGELOG). And the commands that a sentence of the docstring of tools/usage_evals.py names.

Run from the repository root:  python3 tests/test_v21238.py
"""
import contextlib
import hashlib
import io
import json
import re
import sys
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
SENTENCE = (" For a coefficient already estimated, `inference.detectable_effect(estimate, se, df)` prints the interval and that effect in "
            "one call (v2.12.38).")
# the map of topics of teaching.md lists every public function of inference.py (tests/test_curriculum_map.py)
MAP = "`inference.n_for_power`, `inference.detectable_effect`, `simulation.power_mde` |"
MAP_V21237 = "`inference.n_for_power`, `simulation.power_mde` |"
LISTED = ("    detectable_effect(estimate, se, df=None)  after a test that does not reject: the interval and the smallest effect\n"
          "                                              that test would detect with 80% power, from the estimate and its SE\n")
RULES_V21237 = "0ce9fd2f729f9a738afa012f06d6f34c21461d69ebddc4851e853b8865fc27c5"
FOUND_V21237 = "9ef90d79d870accb8a276b3d658a5a954e6907c7185a0651f04fffc4a863e0e1"
TEACH_V21237 = "d1361f28fdc98157b3640f8e6d371ff98d1fac4bfd88ee33ee89d57283036ebd"
CASES_V21237 = "70d7d1f0184e4caa60d7bec9d04fda467bd75f465b6c6e8b83a466cbe081583d"
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 38)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.38 — ", 1)[1].split("\n## v2.12.37 — ", 1)[0] if "## v2.12.38 — " in cl else ""
check("version 2.12.38 or later in reporting.py and the marketplace; the v2.12.38 entry of the CHANGELOG exists, before v2.12.37's, with "
      "no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 38) and version(mkt["version"]) >= (2, 12, 38)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.38 — ") < cl.index("## v2.12.37 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

# ---------------------------------------------------------------------------------- where the package names the function
found, teach, src = raw(FOUND).decode("utf-8"), raw(TEACH).decode("utf-8"), raw(INF).decode("utf-8")
check("the package names the function in three places, each once: the list of functions at the top of inference.py, one sentence of section "
      "6 of statistics-foundations.md, right after the one on the effect a study could have detected, and the entry on tests and power of "
      "the map of teaching.md",
      lambda: (src.count(LISTED) == 1 and src.index(LISTED) < src.index("\nimport ") and found.count(SENTENCE) == 1
               and "an equivalence test against a margin that matters." + SENTENCE in found
               and found.index("\n## 6") < found.index(SENTENCE) < found.index("\n## 7")
               and teach.count(MAP) == 1 and "| Tests: logic, errors, power | 0 |" in teach.split(MAP)[0].rsplit("\n", 1)[1],
               (src.count(LISTED), found.count(SENTENCE), teach.count(MAP))))


def _call_runs():
    """The call the sentence shows, run as written with a coefficient, its standard error and the degrees of freedom of 60 clusters: it
    prints the interval and the detectable effect, as the sentence says."""
    call = re.search(r"`(inference\.detectable_effect\(estimate, se, df\))` prints the interval and that effect", SENTENCE).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = eval(call, {"inference": inference, "estimate": -0.0302, "se": 0.0666, "df": 59})  # noqa: S307
    text = out.getvalue()
    return (res["df"] == 59.0 and not res["rejects"] and "95% CI [-0.16347, 0.1031]" in text
            and "would detect an effect of 0.1897 or more" in text and "effect: -0.0302" in text), text


check("the call the sentence shows runs as written (estimate, se, df) and prints what the sentence says: the interval and the effect the "
      "test could have detected", _call_runs)



def _noncentral_calls():
    found = []
    for path in sorted((ROOT / "econometrics" / "scripts").glob("*.py")):
        for m in re.finditer(r"\b(?:nct|ncx2|ncf|nctdtr\w*|ncfdtr\w*|chndtr\w*|TTestIndPower|TTestPower|FTestAnovaPower|FTestPower|GofChisquarePower)\b"
                             r"|statsmodels\.stats\.power", path.read_text(encoding="utf-8")):
            found.append((path.name, m.group(0)))
    return not found and len(list((ROOT / "econometrics" / "scripts").glob("*.py"))) >= 20, found


check("no script of the package has the name of a noncentral distribution of scipy (nct, ncx2, ncf, the nctdtr family of scipy.special) "
      "or of a power class of statsmodels, which rest on them: the power of the t tests is the integral of inference.py for the three "
      "alternatives, also for 'greater', where scipy 1.18.1's upper tail showed no defect. It reads names: a call built at run time "
      "(getattr) is not seen", _noncentral_calls)


def _marked(cmd):
    files = {}
    ue.shell_written(cmd, files)
    return "a.py" in files


check("the docstring of tools/usage_evals.py on the mark of a script the shell may have rewritten says what the code does: a command that "
      "sends its output to a file with >, >>, | tee or | Out-File gets it, and so do | Set-Content, | Tee-Object, | tee /dev/null and "
      "> NUL; one that uses 2>, 1> or &>, or > to /dev/null or to $null, or that only runs the script, does not",
      lambda: ([_marked(c) for c in ("python a.py > out.txt", "python a.py >> log.txt", "python a.py | tee out.txt",
                                     "python a.py | Out-File out.txt", "python a.py 2>&1 | tee o.txt", "python a.py | Set-Content out.txt",
                                     "python a.py | Tee-Object out.txt", "python a.py | tee /dev/null", "python a.py > NUL")] == [True] * 9
               and [_marked(c) for c in ("python a.py 2> err.txt", "python a.py 1> o.txt", "python a.py &> all.txt",
                                         "python a.py > /dev/null", "python a.py > $null", "python a.py >/dev/null 2>&1",
                                         "python a.py")] == [False] * 7
               and "with >, >>, | tee or | Out-File and names the script gets" in " ".join((ue.__doc__ or "").split())
               and "so do | Set-Content, | Tee-Object, | tee /dev/null and > NUL" in " ".join((ue.__doc__ or "").split())
               and "with 2>, 1> or &>, or with > to /dev/null or to $null, does not" in " ".join((ue.__doc__ or "").split())))

if CURRENT:
    cases = ue.load_cases()
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.38",
          lambda: mkt["version"] == "2.12.38" and cl.split("\n## ", 2)[1].startswith("v2.12.38 — "))
    check("the script skeleton and SKILL.md do not send to the function in this release: interpretation-rules.md is the file of v2.12.37, "
          "byte for byte (its SHA-256), and neither it nor SKILL.md names the function; tools/usage_cases.json is that release's too, so the "
          "arm injected of L1 and L2 still takes out the comment on the decimals",
          lambda: (hashlib.sha256(raw(RULES)).hexdigest() == RULES_V21237 and b"detectable_effect" not in raw(RULES)
                   and b"detectable_effect" not in raw("econometrics/SKILL.md")
                   and hashlib.sha256(raw("tools/usage_cases.json")).hexdigest() == CASES_V21237
                   and all("at least 4 decimals" in cases[c]["inject"]["old"] for c in ("L1", "L2")),
                   hashlib.sha256(raw(RULES)).hexdigest()))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})

    def _package():
        """Every file of the package but inference.py, with the three other changes undone: the version number, the sentence of
        statistics-foundations.md and the function's name in the map of teaching.md."""
        h = hashlib.sha256()
        for f in files:
            if f == INF:
                continue
            data = (raw(f).replace(b'SKILL_VERSION = "2.12.38"', b'SKILL_VERSION = "2.12.37"') if f == REP
                    else raw(f).replace(SENTENCE.encode(), b"") if f == FOUND
                    else raw(f).replace(MAP.encode(), MAP_V21237.encode()) if f == TEACH else raw(f))
            h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            packed = tuple(z.read(f).replace(b"\r\n", b"\n") for f in (INF, FOUND, TEACH, RULES))
        same = packed == tuple(raw(f) for f in (INF, FOUND, TEACH, RULES))
        return (len(files) == 66 and h.hexdigest() == "7f1840ad9c1e7c762d06e3c6818b9de40560804301e7116217bbc0fd38306d64"
                and hashlib.sha256(raw(FOUND).replace(SENTENCE.encode(), b"")).hexdigest() == FOUND_V21237
                and hashlib.sha256(raw(TEACH).replace(MAP.encode(), MAP_V21237.encode())).hexdigest() == TEACH_V21237
                and same), (len(files), h.hexdigest(), same)

    check("the package is that of v2.12.37 but for four things: the version number, one sentence of statistics-foundations.md and one entry "
          "of the map of teaching.md that name the function, and inference.py. The 65 other files of the scripts, the references, SKILL.md, "
          "the entry points, the hooks and the agents, with the first three undone, have the SHA-256 of that release; the function and the "
          "two texts are in the packed files", _package)

    CURVE_DOC = ("The t power is that of the noncentral t distribution, exact under normality,\n"
                 "    computed by one integral against the normal density (v2.12.38: scipy's own noncentral t returns no number for some\n"
                 "    of these cells, a power of 1 among them; with it n_for_power stopped at an n that was too small). It is NaN when n\n"
                 "    leaves no degrees of freedom.\n")
    CURVE = ('                if alternative == "two-sided":\n'
             "                    pw = _t_power(nc, df, stats.t.ppf(1 - alpha / 2, df), two_sided=True)\n"
             '                elif alternative == "greater":\n'
             "                    pw = _t_power(nc, df, stats.t.ppf(1 - alpha, df))\n"
             "                else:                             # P(T < -c) with nc is P(T > c) with -nc\n"
             "                    pw = _t_power(-nc, df, stats.t.ppf(1 - alpha, df))\n")
    CURVE_V21237 = ('                if alternative == "two-sided":\n'
                    "                    c = stats.t.ppf(1 - alpha / 2, df)\n"
                    "                    pw = stats.nct.sf(c, df, nc) + stats.nct.cdf(-c, df, nc)\n"
                    '                elif alternative == "greater":\n'
                    "                    pw = stats.nct.sf(stats.t.ppf(1 - alpha, df), df, nc)\n"
                    "                else:\n"
                    "                    pw = stats.nct.cdf(-stats.t.ppf(1 - alpha, df), df, nc)\n")

    N_DOC = ('not "what is the truth".\n'
             "    The search goes up to max_n, included (v2.12.38: it used to stop at the last power of 2 below it); a\n"
             "    ValueError says so when no n up to max_n reaches the power. The printed line gives the target power with up\n"
             '    to 4 significant digits (99.9%, not 100%)."""\n')
    N_SEARCH = ("    while f(hi) < power:\n"
                "        if hi >= max_n:\n"
                '            raise ValueError(f"power {power} not reached with n up to max_n = {max_n}")\n'
                "        lo, hi = hi, min(hi * 2, max_n)\n")
    N_SEARCH_V21237 = ("    while f(hi) < power:\n"
                       "        lo, hi = hi, hi * 2\n"
                       "        if hi > max_n:\n"
                       '            raise ValueError(f"power {power} not reached below n = {max_n}")\n')
    N_LINE = ('        print(f"\\nTo detect a difference of {effect:g} (d = {effect / sd:.3g}) with power {_pct(power)} at alpha "\n'
              "              f\"{alpha:g}: n = {out['n']} {unit} (power {out['power']:.4g})\")\n")
    N_LINE_V21237 = ('        print(f"\\nTo detect a difference of {effect:g} (d = {effect / sd:.3f}) with power {power:.0%} at alpha "\n'
                     "              f\"{alpha:g}: n = {out['n']} {unit} (power {out['power']:.3f})\")\n")

    def _inference_only_adds():
        """inference.py against v2.12.37's, kept here as the SHA-256 of what is left when what this release did is undone: the function
        with its integral and its helpers, two lines of the module's list, the import of optimize and special, the helper of the version;
        in power_curve, the lines of the t power and a sentence of its docstring; in n_for_power, the search, the printed line and a
        sentence of its docstring."""
        a, b = src.index("\n\n_DET_X, _DET_W = "), src.index("\n\ndef adjust_pvalues(")
        old = src[:a] + src[b:]
        for now, before in (("from scipy import optimize, special, stats\n", "from scipy import stats\n"), (LISTED, ""),
                            ("def _skill_version():\n    from reporting import SKILL_VERSION\n    return SKILL_VERSION\n\n\n", ""),
                            (CURVE_DOC, "The t power uses the noncentral t distribution, exact under normality.\n"), (CURVE, CURVE_V21237),
                            (N_DOC, 'not "what is the truth"."""\n'), (N_SEARCH, N_SEARCH_V21237), (N_LINE, N_LINE_V21237)):
            if old.count(now) != 1:
                return False, now
            old = old.replace(now, before)
        return hashlib.sha256(old.encode()).hexdigest() == "29d9c1581a1738b1e6b84ba4059c57ffcaee6d2636c688fea7a14c34479bb6e5", hashlib.sha256(old.encode()).hexdigest()

    check("inference.py changed in three places: it gained the function, with its integral, its helpers, its two lines in the module's list, "
          "an import and the version helper; in power_curve the integral took the place of scipy's noncentral t (the lines of the t power "
          "and one sentence of its docstring, kept here as they were); and in n_for_power the search goes up to max_n and the printed line "
          "gives the target as given (four lines of each, and a sentence of the docstring). With the three undone it is the file of "
          "v2.12.37 (SHA-256)",
          _inference_only_adds)
else:
    print("SKIP the three places, the texts and the files of v2.12.37: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
