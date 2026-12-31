"""v2.12.28: with show=False the functions outside reporting that return warnings print them; simulation,
finance_empirics and text_data import _console: the release's own checks.

The behaviour is tested in tests/test_quiet.py and tests/test_windows_console.py. This file holds what belongs to the
release: the version in its three places, that SKILL.md is still the file of v2.12.25, the section of
interpretation-rules.md and the CHANGELOG entry with each measured number once and in the same words in both (the
measurement is in claude/medicoes-v2.12.28.md and claude/scripts/v21228 of the development repository), each
statement of the two texts about what the functions do tried on the functions, and the package. A check that finds
a sentence of the entry can say that the sentence is there, not that it is true: what the records say is for a
reader of the development repository.

Run from the repository root:  python3 tests/test_v21228.py
"""
import ast
import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "econometrics" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401
import _quiet  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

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


def read(rel):
    return (ROOT / rel).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def flat(text):
    return " ".join((text or "").split())


def missing(text, words, n=1):
    return [w for w in words if text.count(w) != n]


def version(v):
    return tuple(int(x) for x in v.split("."))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def said(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fn(*a, **k)
    return buf.getvalue(), r


def fresh():
    _quiet._SHOWN.clear()
    _quiet._CAPPED.clear()


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.28 — ", 1)[1].split("\n## v2.12.27 — ", 1)[0] if "## v2.12.28 — " in cl else ""
ef = flat(entry)
check("version 2.12.28 or later in reporting.py and the marketplace; the v2.12.28 entry of the CHANGELOG exists, before "
      "v2.12.27's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 28) and version(mk["version"]) >= (2, 12, 28)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.28 — ") < cl.index("## v2.12.27 — "),
               (reporting.SKILL_VERSION, mk["version"], entry.count("@@"))))

# ---- SKILL.md is still the file of v2.12.25
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.25")
check("SKILL.md did not change in v2.12.28: with every later documented change undone it is the file of v2.12.25 "
      "(SHA-256, line ends as LF), tests/skillmd_changes.py registers no change for 2.12.26 to 2.12.28, and the entry "
      "says so",
      lambda: (bad == [] and sha(undone) == "6bb6110d0b4c398ebbfaabbe6b4787ca14fe457fac88bca1c9f426b8a5c35b82"
               and not {"2.12.26", "2.12.27", "2.12.28"} & {v for v, _ in SC.CHANGES["SKILL.md"]}
               and "`SKILL.md` did not change, so no routing round was run." in ef, (bad, sha(undone))))

# ---- the section of interpretation-rules.md and the CHANGELOG entry
rules = read("econometrics/references/interpretation-rules.md")
sec = rules.split("## Rules added in v2.12.28\n", 1)[1].split("\n## Rules added in ", 1)[0] \
    if "## Rules added in v2.12.28\n" in rules else ""
sf = flat(sec)
check("interpretation-rules.md has the section of v2.12.28 before the one of v2.12.27, with its five bullets and no "
      "placeholder",
      lambda: (rules.index("## Rules added in v2.12.28\n") < rules.index("## Rules added in v2.12.27\n")
               and "@@" not in sec and re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)
               == ["With `show=False` a returned warning is still printed, outside `reporting` too.",
                   "A warning that is not printed is still an entry of `warnings`.",
                   "A call made inside the skill prints nothing.", "What was measured, and what was not.",
                   "`simulation`, `finance_empirics` and `text_data` on a cp1252 output."],
               re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)))
SAMPLE = ("Of the 138 functions outside `reporting` that take `show`, 83 return warnings",
          "the test suite makes 73 of them return one, with no disagreement with the reading",
          "26 scripts delivered in saved Claude Code sessions", "25 were run again (one passed 15 minutes)",
          "574 calls made by the script with `show=False`, 437 of which returned a warning, 1,698 warnings in 15 of the "
          "scripts", "837 of them are in the script's own output", "488 from one function in one script, a bootstrap that "
          "refits a model 400 times, and 17 in 8 scripts and 5 functions (`inference.describe_dist` 11, "
          "`sequential.peeking_size` 3, `volatility.garch_fit`, `causal.att_gt` and `ts_univariate.ts_identify` 1 each)",
          "The answers of those sessions were not read", "812 warnings of the bootstrap",
          "356 more are there only by their first 50 characters",
          "17 functions that take no `show`, return warnings and print nothing in any call",
          "the sixth warning of one kind from `describe_dist` called on six columns",
          "the script with the bootstrap prints 120 lines", "at most 16 lines in each of the other scripts",
          "in 12 of the 16 pairs of functions where the inner one returned a warning",
          "18 functions that take `show` and only print a warning with `show=True`, or return it under another key")
check("the section and the CHANGELOG entry give the sample once each, in the same words (the numbers are those of the "
      "record of the development repository, which this test cannot count)",
      lambda: (not missing(sf, SAMPLE) and not missing(ef, SAMPLE), (missing(sf, SAMPLE), missing(ef, SAMPLE))))
LIMITS = ("Not measured: Windows; sessions of the Claude app; Jupyter; what a session does with these lines.",
          "Measured in a Linux container with the output set to cp1252, not on Windows.")
check("both texts say what was not measured, each limit once",
      lambda: (not missing(sf, LIMITS) and not missing(ef, LIMITS), (missing(sf, LIMITS), missing(ef, LIMITS))))
check("the entry says who added the form released and when (after the bootstrap was seen), and that the user chose it",
      lambda: (ef.count("The form released was added by the author after he saw the bootstrap, and is said so here") == 1
               and ef.count("The user chose it, with five.") == 1 and ef.count("the user took it") == 1))

# ---- the statements of the two texts, tried on the functions
import diagnostics  # noqa: E402
import inference  # noqa: E402
import risk  # noqa: E402

rng = np.random.default_rng(2122800)


_base = np.exp(np.random.default_rng(2122800).normal(size=30))


def skewed(k):
    """A series with outliers, skewness and heavy tails: describe_dist returns three warnings, one of each kind, with
    other numbers as k changes (fixed data: the same series for the same k)."""
    return pd.Series(np.r_[_base * (1 + 0.07 * k), 9.0 + 1.5 * k, 14.0 + 2.5 * k], name="income")


def _example_line():
    fresh()
    out, r = said(inference.describe_dist, skewed(0), show=False)
    line = "inference.describe_dist (show=False) returned 3 warnings:"
    return (len(r["warnings"]) == 3 and out.split("\n")[0] == "  " + line and sf.count(f"`{line}`") == 1
            and ef.count(f"`{line}`") == 1 and [ln for ln in out.split("\n")[1:4]] == ["    WARNING: " + w for w in r["warnings"]],
            out)


check("the line both texts give as the example is the line describe_dist prints for a series with three warnings, "
      "with each warning in full under it, after 'WARNING: '", _example_line)


def _five_then_one_line():
    fresh()
    runs = [said(inference.describe_dist, skewed(k), show=False) for k in range(9)]
    screen = "".join(o for o, _ in runs)
    good, seen = True, []
    for word in ("outside Tukey's fences", "skewness", "excess kurtosis"):         # the three kinds
        texts = []
        for _, r in runs:
            texts += [w for w in r["warnings"] if word in w and w not in texts]
        seen.append(len(texts))
        good = (good and len(texts) >= 6 and all(screen.count("    WARNING: " + t + "\n") == 1 for t in texts[:5])
                and all(t not in screen for t in texts[5:]))
    cap = [ln for ln in screen.split("\n")
           if "5 texts of this kind of warning were printed in full; the next ones are not printed in this process "
              'and are in result["warnings"]. Kind: ' in ln]
    return (good and len(cap) == 3 and len(set(cap)) == 3 and all("#" in ln.split("Kind: ")[1] for ln in cap)
            and runs[-1][0] == "" and all(len(r["warnings"]) == 3 for _, r in runs), (seen, len(cap), runs[-1][0]))


check("'at most five texts of one kind', 'one line says that the next ones of that kind are not printed', 'that line "
      "is printed once' and 'a call whose warnings are all past the five prints nothing' (both texts), tried on nine "
      "calls of describe_dist, each with three warnings and six or more different texts of each kind in all: the "
      "first five texts of each kind are on the screen once, the later ones are not, there is one line for each of "
      "the three kinds, with '#' for the numbers, and the last call prints nothing", _five_then_one_line)


def _printed_before():
    fresh()
    x = skewed(0)
    first, _ = said(inference.describe_dist, x, show=False)
    again, r = said(inference.describe_dist, x, show=False)
    with_show, _ = said(inference.describe_dist, x, show=True)
    return (first != "" and again == "" and len(r["warnings"]) == 3 and "(show=False)" not in with_show
            and all(w in with_show for w in r["warnings"]), (again, with_show[:200]))


check("'a call whose warnings were all printed before prints nothing' and 'with show=True nothing changed' (both "
      "texts): the second identical call is silent and still returns the three warnings; show=True prints them and "
      "no line of show=False", _printed_before)


def _no_warning():
    fresh()
    out, r = said(inference.describe_dist, pd.Series(np.linspace(-1.0, 1.0, 40), name="flat"), show=False)
    return (r["warnings"] == [] and out == "", (out, r["warnings"]))


check("'a call without a warning prints nothing' and 'the summary is not printed' (both texts), on describe_dist",
      _no_warning)


def _by_name():
    fresh()
    days = pd.bdate_range("2024-01-01", periods=300)
    ret = pd.Series(rng.normal(0, 0.01, 300), days)
    out, t = said(risk.backtest_var, ret, {"hist": pd.Series(0.5, days)}, show=False)
    two = pd.DataFrame({"a": np.cumsum(rng.normal(size=60)), "b": rng.normal(size=60)})
    out2, t2 = said(diagnostics.stationarity_many, two, show=False, alpha=0.2)
    return ("    NOTICE: (hist) " in out and sf.count("`NOTICE: (hist) ...`") == 1 and ef.count("`NOTICE: (hist) ...`") == 1
            and "    WARNING: (a) " in out2 and "    WARNING: (b) " in out2
            and out2.count("(show=False)") == 1, (out, out2))


check("'risk.backtest_var and diagnostics.stationarity_many keep their warnings by model and by series: the name "
      "comes in front' (both texts), tried: a model named hist, and two series, with one line of the call for the two",
      _by_name)


def _inner_call():
    import bayes
    fresh()
    direct, r1 = said(inference.proportion_ci, 3, 40, show=False)
    fresh()
    through, r2 = said(bayes.beta_binomial, 3, 40, show=False)
    return (len(r1["warnings"]) == 1 and direct.count("WARNING: ") == 1 and through == "" and r2["warnings"] == [],
            (direct, through))


check("'a call made inside the skill prints nothing' and 'a warning of an inner call that the calling function does "
      "not pass on is still only in the result of the inner call' (both texts), tried: proportion_ci(3, 40) warns when "
      "called here, and beta_binomial(3, 40), which calls it, prints nothing and returns no warning", _inner_call)


def _warn_too():
    names = {"causal": ["dml_sensitivity", "dml_bounds"], "specification": ["oster", "ovb_bounds"]}
    found = []
    for m, fns in names.items():
        tree = ast.parse(read(f"econometrics/scripts/{m}.py"))
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and n.name in fns:
                calls = [c for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                         and c.func.attr == "warn" and isinstance(c.func.value, ast.Name) and c.func.value.id == "warnings"]
                tells = [c for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                         and c.func.attr == "tell"]
                found.append((n.name, bool(calls), bool(tells)))
    words = ("Four functions (`causal.dml_sensitivity`, `causal.dml_bounds`, `specification.oster`, "
             "`specification.ovb_bounds`) also pass each warning to `warnings.warn`")
    return (sorted(found) == [("dml_bounds", True, True), ("dml_sensitivity", True, True), ("oster", True, True),
                              ("ovb_bounds", True, True)] and sf.count(words) == 1 and ef.count(words) == 1, found)


check("the four functions both texts name call warnings.warn and hand their result to the helper (read in the source; "
      "tests/test_quiet.py calls one of them)", _warn_too)


def _new_interpreter():
    code = ("import sys\nsys.path.insert(0, %r)\nimport numpy as np, pandas as pd, inference\n"
            "x = pd.Series(np.r_[np.ones(24), 40.0], name='x')\n"
            "inference.describe_dist(x, show=False)\ninference.describe_dist(x, show=False)\n" % str(SCRIPTS))
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout for _ in range(2)]
    return (outs[0] == outs[1] and outs[0].count("(show=False) returned") == 1
            and ef.count('"In the process" is the interpreter') == 1, outs)


check("'in the process is the interpreter' (the entry): each of two new interpreters prints the warnings of two "
      "identical calls once", _new_interpreter)


def _console_three():
    words = ("the lesson of `demo_multicollinearity`, a row label of the tests of `market_model`, a column of the top "
             "features of `train_classifier`")
    imports = []
    for m in ("simulation", "finance_empirics", "text_data"):
        tree = ast.parse(read(f"econometrics/scripts/{m}.py"))
        imports.append(any(isinstance(n, ast.Import) and any(a.name == "_console" for a in n.names) for n in tree.body))
    return (imports == [True, True, True] and sf.count(words) == 1 and ef.count(words) == 1
            and "fixes the list of the 15 modules found (the 12 that print such a character and these three)" in ef,
            imports)


check("the three modules both texts name import _console, and the texts name what each returns (the run on a cp1252 "
      "output is in tests/test_windows_console.py)", _console_three)

# ---- statements that entered after the first review
def _relay():
    words = ('Section 5 of `SKILL.md` says "Relay every entry of `warnings` to the user", and that is not changed: the '
             "printed lines are the first texts of each kind, not all the warnings.")
    rest = ("Past the five, or with a text already printed, a warning is only in the returned object; so is every "
            "warning of the 17 functions that take no `show` and print in no call; the 18 functions counted below print "
            "theirs only with `show=True` or return it under another key; and a warning of an inner call that the "
            "calling function does not pass on is not in that function's `warnings`: the script holds it only where "
            "the function keeps the inner result inside its own (`volatility.garch_fit` keeps that of "
            "`sign_bias_test` under `\"sign_bias\"`).")
    return (sf.count(words) == 1 and ef.count(words) == 1 and sf.count(rest) == 1 and ef.count(rest) == 1
            and "Relay every entry of `warnings` to the user." in read("econometrics/SKILL.md"))


check("both texts say that a warning that is not printed is still to be relayed, in the words of section 5 of "
      "SKILL.md, which has that sentence, and where such a warning is: in the returned object past the five or with "
      "a text already printed, and for the 17 functions without `show`; and for an inner call that does not pass it "
      "on, only where the calling function keeps the inner result inside its own", _relay)


def _garch_keeps():
    """The example of that sentence on a real call: a series with ARCH at lag 5 only, which a GARCH(1,1) leaves in
    z², so that the inner call of sign_bias_test returns its warning."""
    import volatility
    g = np.random.default_rng(7)
    n = 1500
    e = g.normal(size=n + 50)
    r = np.zeros(n + 50)
    for t in range(5, n + 50):
        r[t] = np.sqrt(0.2 + 0.7 * r[t - 5] ** 2) * e[t]
    s = pd.Series(r[50:], index=pd.bdate_range("2015-01-01", periods=n))
    fresh()
    o, fit = said(volatility.garch_fit, s, "garch", show=False)
    inner = [w["message"] if isinstance(w, dict) else str(w) for w in fit["sign_bias"]["warnings"]]
    own = " ".join(str(w) for w in fit["warnings"])
    return (len(inner) >= 1 and not any(m in own for m in inner) and not any(m[:40] in o for m in inner)
            and "sign_bias_test (show=False)" not in o
            and o.startswith("  volatility.garch_fit (show=False) returned "), (len(inner), o[:120]))


check("the example of that sentence on a real call (review r3): volatility.garch_fit keeps the result of its inner "
      "call of sign_bias_test under \"sign_bias\"; the warning of that call is there, and it is neither in "
      "garch_fit's own warnings nor on the screen", _garch_keeps)


def _default_show():
    import specification
    import statsmodels.api as sm
    g = np.random.default_rng(5)
    X = pd.DataFrame({"d": g.normal(size=120), "c": g.normal(size=120)})
    yv = 1.0 + 0.5 * X["d"] + 0.8 * X["c"] + g.normal(size=120)
    m0 = sm.OLS(yv, sm.add_constant(X[["d"]])).fit()
    m1 = sm.OLS(yv.iloc[:100], sm.add_constant(X.iloc[:100])).fit()        # another sample: a warning
    fresh()
    out, r = said(specification.oster, m0, m1, "d")                         # `show` is not passed
    words = ("`specification.oster` and `specification.ovb_bounds` have `show=False` as their default: a call that "
             "does not pass `show` prints these lines too.")
    import inspect
    defaults = [inspect.signature(f).parameters["show"].default for f in (specification.oster, specification.ovb_bounds)]
    return (defaults == [False, False] and len(r["warnings"]) >= 1
            and out.startswith("  specification.oster (show=False) returned ") and sf.count(words) == 1
            and ef.count(words) == 1, (defaults, out[:120]))


check("'oster and ovb_bounds have show=False as their default: a call that does not pass show prints these lines too' "
      "(both texts), tried on oster with two samples", _default_show)


def _nine_more():
    nine = ["backtest", "dag", "dependence", "estimation", "hte", "linear_models", "regimes", "risk", "segments"]
    words = ("because the helper of this version imports `_console` (`backtest`, `dag`, `dependence`, `estimation`, "
             "`hte`, `linear_models`, `regimes`, `risk`, `segments`)")

    def imports(module, name):
        tree = ast.parse(read(f"econometrics/scripts/{module}.py"))
        return any(isinstance(n, ast.Import) and any(a.name == name for a in n.names) for n in tree.body)
    return (all(imports(m, "_quiet") and not imports(m, "_console") for m in nine) and imports("_quiet", "_console")
            and sf.count(words) == 1 and ef.count(words) == 1, [m for m in nine if imports(m, "_console")])


check("the nine modules both texts name get _console through the helper: each imports _quiet and not _console "
      "itself, and _quiet imports _console", _nine_more)


def _no_show():
    found = []
    for p_ in sorted(SCRIPTS.glob("*.py")):
        if p_.name.startswith("_") or p_.stem == "reporting":
            continue
        for n in ast.parse(p_.read_text(encoding="utf-8")).body:
            if not isinstance(n, ast.FunctionDef) or n.name.startswith("_"):
                continue
            if "show" in [a.arg for a in n.args.args + n.args.kwonlyargs]:
                continue
            doc = n.body[0].value if (isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)) else None
            writes = any((isinstance(x, ast.Constant) and x.value == "warnings" and x is not doc)
                         or (isinstance(x, ast.keyword) and x.arg == "warnings") for x in ast.walk(n))
            prints = any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in ("print", "_print_findings")
                         for x in ast.walk(n))
            if writes and not prints:
                found.append(f"{p_.stem}.{n.name}")
    named = ["estimation.mle", "estimation.nls", "estimation.bootstrap", "causal.aipw", "risk.christoffersen",
             "risk.dq_test"]
    return (len(found) == 17 and all(f in found for f in named), found)


check("'17 functions that take no show, return warnings and print nothing in any call' (both texts), counted in the "
      "source: public functions without `show` that write a \"warnings\" entry and call neither print nor "
      "_print_findings, the six named among them", _no_show)


def _vecm_message():
    words = ('so is `multivariate.vecm_fit` when the rank is zero or full (its reading is under `"message"`)')
    src_ = read("econometrics/scripts/multivariate.py")
    return (sf.count(words) == 1 and ef.count(words) == 1 and 'out["message"] = msg' in src_
            and '"message"        str, only with rank 0 or k' in src_)


check("both texts name the path of vecm_fit that was not changed (its reading under \"message\" with rank 0 or full), "
      "as the function's docstring and code have it", _vecm_message)

def _adapter():
    """The sentence of both texts, and a scan of the source for the kind of function the second review found: a
    public function that returns what a function wired to the helper returned (directly, or through a name it was
    assigned to) and does not hand its own result to the helper. Such a function is silent when it is called with
    show=False: the call it makes is one made inside the skill."""
    words = ("`did_sensitivity.honest_did_from` takes no `show` of its own and hands the one among its keyword "
             "arguments to `honest_did`: called with `show=False` it prints the warnings it returns, under its own "
             "name (until the second review found it, it printed nothing).")
    trees = {p_.stem: ast.parse(p_.read_text(encoding="utf-8")) for p_ in sorted(SCRIPTS.glob("*.py"))
             if not p_.name.startswith("_") and p_.stem != "reporting"}

    def tells(fn):
        return any(isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "tell"
                   and isinstance(x.func.value, ast.Name) and x.func.value.id == "_quiet" for x in ast.walk(fn))
    wired = {m: {n.name for n in t.body if isinstance(n, ast.FunctionDef) and tells(n)} for m, t in trees.items()}
    silent = []
    for m, t in trees.items():
        module_of, from_import = {}, {}                 # the names a module gives to the others and to their functions
        for x in ast.walk(t):
            if isinstance(x, ast.Import):
                module_of.update({a.asname or a.name: a.name for a in x.names})
            if isinstance(x, ast.ImportFrom) and x.module:
                from_import.update({a.asname or a.name: (x.module, a.name) for a in x.names})

        def wired_call(c):
            if not isinstance(c, ast.Call):
                return False
            f = c.func
            if isinstance(f, ast.Name):
                return f.id in wired[m] or (f.id in from_import
                                            and from_import[f.id][1] in wired.get(from_import[f.id][0], ()))
            return (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                    and f.attr in wired.get(module_of.get(f.value.id, f.value.id), ()))
        for n in t.body:
            if not isinstance(n, ast.FunctionDef) or n.name.startswith("_") or n.name in wired[m]:
                continue
            got = {tg.id for x in ast.walk(n) if isinstance(x, ast.Assign) and wired_call(x.value)
                   for tg in x.targets if isinstance(tg, ast.Name)}
            if any(isinstance(x, ast.Return) and x.value is not None
                   and (wired_call(x.value) or (isinstance(x.value, ast.Name) and x.value.id in got))
                   for x in ast.walk(n)):
                silent.append(f"{m}.{n.name}")
    return (sf.count(words) == 1 and ef.count(words) == 1 and not silent
            and "honest_did_from" in wired["did_sensitivity"] and sum(len(v) for v in wired.values()) >= 84,     # v2.12.41: 84 in this release, more since
            (silent, sum(len(v) for v in wired.values())))


check("'honest_did_from takes no show of its own and hands the one among its keyword arguments to honest_did: called "
      "with show=False it prints the warnings it returns' (both texts): it hands its result to the helper, 84 "
      "functions did in this release (the 83 and this one; no fewer do now), and no public function is left that returns the call of one of them, or "
      "a name assigned from it, without handing its own result to the helper (read in the source; the scan does "
      "not see other shapes of such a function)", _adapter)


def _number_names():
    words = ("unless the name is itself a number (the labels 0, 1, 2 of a table built from an array, a year) or has "
             "digits that are not after an ASCII letter, an underscore, a digit or a full stop (`sales-2019`, "
             "`Q1 2019`, `sales(2019)`, `2019Q1`, and `caf\u00e91`, where the letter before the digit has an accent): "
             "such names are one kind (`dependence.rank_correlations` on six columns labelled 0 to 5 with too few rows "
             "returns 15 notices and prints 5), and the line of the call says how many are not printed.")
    import dependence
    fresh()
    o, r = said(dependence.rank_correlations, pd.DataFrame(np.random.default_rng(3).normal(size=(8, 6))), show=False)
    ws = r.attrs["warnings"]
    return (sf.count(words) == 1 and ef.count(words) == 1 and len(ws) == 15 and o.count("    NOTICE: ") == 5
            and o.startswith("  dependence.rank_correlations (show=False) returned 15 warnings; 5 printed below, 10 not "
                             "printed (past the 5 texts of a kind); all are in result.attrs[\"warnings\"]:\n")
            and _quiet._NUM.sub("#", "sales-2019 ~ Q1 2019 ~ 2019Q1 ~ gdp.2020 ~ x1") == "sales-# ~ Q1 # ~ #Q1 ~ gdp.2020 ~ x1"
            and _quiet._NUM.sub("#", "sales(2019) ~ caf\u00e91 ~ pre\u00e7o1") == "sales(#) ~ caf\u00e9# ~ pre\u00e7o1",
            (len(ws), o[:160]))


check("'unless the name is itself a number ... or has digits that are not after an ASCII letter, an underscore, a "
      "digit or a full stop: such names are one kind "
      "(rank_correlations on six columns labelled 0 to 5 returns 15 notices and prints 5), and the line of the call "
      "says how many are not printed' (both texts), on that call and on the names the sentence gives", _number_names)


def _every_name():
    words = ("and each name has its own five, so one call prints the warnings of every name, however many (a table of "
             "300 series with a warning each prints 301 lines): the five bound the texts of one name across calls, not "
             "the lines of one call. None of the 25 delivered scripts returned a warning by name, so this was measured "
             "on none.")
    import diagnostics
    g = np.random.default_rng(5)
    tab = pd.DataFrame({f"s{i:03d}": np.cumsum(g.normal(size=60)) for i in range(300)})
    fresh()
    o, r = said(diagnostics.stationarity_many, tab, show=False, alpha=0.2)
    n_w = o.count("    WARNING: (s")            # 300 with the versions of the container: one warning for each series
    return (sf.count(words) == 1 and ef.count(words) == 1 and int((r["Warnings"] != "").sum()) == 300
            and n_w >= 300 and o.count("\n") == 1 + n_w and all(f"    WARNING: (s{i:03d}) " in o for i in range(300))
            and "texts of this kind" not in o, (int((r["Warnings"] != "").sum()), n_w, o.count("\n")))


check("'each name has its own five, so one call prints the warnings of every name, however many (a table of 300 "
      "series with a warning each prints 301 lines)' (both texts), on stationarity_many with 300 series: one line of "
      "the call and one for each warning, every series named, no line of a kind", _every_name)


def _repeats():
    words = ("its line says how many are printed below, how many repeat a text printed below or before and how many "
             "are past the five.")
    fresh()
    said(_quiet.tell, {"warnings": ["said before"]}, False, "mod.words")
    o, _ = said(_quiet.tell, {"warnings": ["said before"] + [f"skewness {i}.5: report the median" for i in range(7)]},
                False, "mod.words")
    return (sf.count(words) == 1 and ef.count(words) == 1
            and o.startswith("  mod.words (show=False) returned 8 warnings; 5 printed below, 1 repeats a text printed "
                             "below or before, 2 not printed (past the 5 texts of a kind); all are in "
                             "result[\"warnings\"]:\n"), o[:200])


check("'its line says how many are printed below, how many repeat a text printed below or before and how many are "
      "past the five' (both texts): the three parts in one line of the helper", _repeats)


# ---- VALIDATION.md, the audit tool, counts and package
val = read("VALIDATION.md")


def _real_calls():
    """v2.12.41: the sentence of VALIDATION.md with the numbers it has today (in v2.12.28: 83 functions, 10 with a real call, the other
    73), which must add up: the functions with a real call and the others are all the functions that call the helper."""
    m = re.findall(r"on the source of the (\d+) functions that call it .*? and on (\d+) of them with a real call "
                   r"\(`tests/test_quiet\.py`\); the other (\d+) are not called there with a warning", val)
    return len(m) == 1 and int(m[0][0]) >= 83 and int(m[0][1]) >= 10 and int(m[0][1]) + int(m[0][2]) == int(m[0][0])
# v2.12.41 (TST-22 of the backlog): that the count was 317 in this release is what its entry's line of levels says, which the check
# reads; the count of VALIDATION.md today is that of a later release (tests/test_validation_md.py counts it against the rows), so here it
# is only required not to be below 317. From v2.12.38 to v2.12.40 this was a list of the functions added since, to edit at each new one
def _count_317():
    m = re.search(r"^(\d+) public functions", val, re.M)
    return bool(m) and int(m.group(1)) >= 317


check("VALIDATION.md says what of the new printing is tested and what is not, and the count of functions is unchanged "
      "(317, as the entry's line of levels says)",
      lambda: (_real_calls() and _count_317()
               and "(317): A replicated against a fixed reference: 153" in ef
               and "(unchanged: no public function was added)" in ef
               and "`did_sensitivity.honest_did_from`, which takes no `show` of its own" in val
               and ef.count("real calls with `show=False` of 10 of the 83 functions") == 1
               and ef.count("for 5 of the 10 and for the adapter the result is compared with that of `show=True` "
                            "value by value") == 1
               and ef.count("The other 73 are not called there with a warning.") == 1))
check("the audit tool's docstring says which of the new lines it does not read, as the entry says",
      lambda: ("5 texts of this kind of warning were printed in full" in flat(read("tools/answer_audit.py"))
               and "reads the warnings printed in full and not the line of a kind (its docstring says so)" in ef))
_M3 = re.search(r"She wrote 21 mutants, of which 13 passed the two test files: (\d+) are caught by a check now, and "
                r"(\d+) are declared not covered", ef)
_MUT = re.search(r"(\d+) mutants of the corrected helper and of its call sites \(the 65 of the second review, (\d+) of them "
                 r"rewritten for the lines its corrections changed, and (\d+) new ones\), (\d+) caught with a FAIL line "
                 r"\(a record of the development repository\); the (\d+) that pass are declared not covered", ef)
check("the entry's sentences on the mutants and on the reviews are records of the development repository that this "
      "test cannot count: they are only required to be there and to add up (the mutants: 65 and the new ones are the "
      "total, and the caught and the ones that pass are the total), each review with its head and its count of "
      "findings, and the sentence that the corrections of the last review had no review",
      lambda: (_MUT is not None and int(_MUT.group(1)) == 65 + int(_MUT.group(3))
               and int(_MUT.group(4)) + int(_MUT.group(5)) == int(_MUT.group(1))
               and ef.count("**Reviews:**") == 1
               and re.search(r"r1, on head `3e74fe0`: no finding of the first severity, 4 of the second, 13 of the third, "
                             r"each reproduced before it was accepted", ef) is not None
               and re.search(r"r2, focused on the corrections of r1 \(head `4539436`\): no finding of the first severity, "
                             r"2 of the second, 7 of the third, each reproduced before it was accepted", ef) is not None
               and re.search(r"r3, focused on the corrections of r2 \(head `708a26b`\): no finding of the first or "
                             r"of the second severity, 6 of the third, each reproduced before it was accepted",
                             ef) is not None
               and _M3 is not None and int(_M3.group(1)) + int(_M3.group(2)) == 13
               and ef.count("**The corrections of r3 have had no review.**") == 1
               and "The corrections of r2 have had no review" not in ef
               and "The corrections of r1 have had no review" not in ef, (_MUT and _MUT.groups(), _M3 and _M3.groups())))
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
_nq = re.search(r"`tests/test_quiet.py`, new, (\d+) checks", ef)
if version(reporting.SKILL_VERSION) == (2, 12, 28):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          lambda: (_m.group(1) == _rc.group(1) == _md.group(1)
                   and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
                   (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1))))
    _run = subprocess.run([sys.executable, str(ROOT / "tests" / "test_quiet.py")], capture_output=True, text=True)
    _last = re.findall(r"^(\d+)/(\d+) checks passed", _run.stdout, re.M)
    check("the number of checks the entry gives for tests/test_quiet.py is the number that file prints in its last "
          "line when it is run here",
          lambda: (_run.returncode == 0 and _last and _last[-1][0] == _last[-1][1] == _nq.group(1),
                   (_run.returncode, _last, _nq and _nq.group(1))))
else:
    print("SKIP the counts of checks: they hold only while 2.12.28 is the current version")
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    names = z.namelist()
    packed = {n: z.read(n).replace(b"\r\n", b"\n").decode("utf-8")
              for n in ("econometrics/scripts/_quiet.py", "econometrics/scripts/inference.py",
                        "econometrics/references/interpretation-rules.md", "econometrics/SKILL.md")
              if n in names}
if version(reporting.SKILL_VERSION) == (2, 12, 28):
    check("the package has this release's _quiet.py, inference.py (which hands its results to it), "
          "interpretation-rules.md and SKILL.md (the same text as the repository's), and nothing of tools/ or tests/",
          lambda: (packed.get("econometrics/scripts/_quiet.py") == read("econometrics/scripts/_quiet.py")
                   and packed.get("econometrics/scripts/inference.py") == read("econometrics/scripts/inference.py")
                   and "_quiet.tell(res, show, \"inference.describe_dist\")" in packed["econometrics/scripts/inference.py"]
                   and packed.get("econometrics/references/interpretation-rules.md") == rules
                   and packed.get("econometrics/SKILL.md") == skill
                   and not [x for x in names if x.startswith(("tools/", "tests/"))], sorted(packed)))
else:
    print("SKIP the package check: it holds only while 2.12.28 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
