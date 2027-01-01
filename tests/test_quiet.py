"""v2.12.28: with show=False, the functions outside reporting that return warnings print them (scripts/_quiet.py).

What is checked, each with an expected output written here by hand (not computed with the helper's own code):
  1. _quiet.tell on constructed results: nothing with show=True; the line of the call and each warning in full with
     show=False; a text printed once in a process; at most five texts of one kind per function and then one line; the
     kind is the code, or the message with its numbers replaced; a text with its own "NOTICE: " is not prefixed;
     warnings kept by name; a table's attrs; results without warnings; a line the output cannot encode; a process
     started by fork starts with an empty record.
  2. A call made by another function of the skill prints nothing (code compiled as a file of the scripts folder,
     and two real pairs: bayes.beta_binomial -> inference.proportion_ci, diagnostics.stationarity_many ->
     diagnostics.stationarity).
  3. The wiring, read from the source: each `return` of the 84 functions listed here hands its value to
     _quiet.tell with `show` and the function's own "module.function"; no other function calls it; the 24 modules
     import _quiet and reporting does not.
  4. Real functions called with show=False: a text warning, a finding (dict), a table's attrs, warnings by name, a
     function that also calls warnings.warn. Each returned warning is on the screen once, the result holds what a
     call with show=True returns (compared value by value: two calls cannot return one object), and a second
     identical call prints nothing.
  5. After the first review: one call with more than five texts of a kind and with the same text twice; where the
     rest is, for a table and for warnings handed in; the kind with negative, scientific and percentage numbers and
     with names that end in digits; warnings by name (each name has its own five; a labelled text); values that are
     not a list of texts or findings; `show` given as 1, 0, None or a numpy bool; an error inside the helper; an
     output whose encoding is not a codec; a scripts folder reached through a link; the path of
     multivariate.svar_sign where the text is under "warning".
  6. After the second review: the adapter did_sensitivity.honest_did_from (no `show` of its own) on a real call;
     a model and a series called "message"; what is no warning and what is not read; an error while the warnings
     are read and an output that cannot be written to; the words of the line of the call for a text that
     repeats; the kind (names, percent, labels); names that are numbers and 300 names; docstrings; the helper
     that compares two results.
  7. After the third review (inside block 6): what the call of causal.att_gt made here to build the input of the
     adapter prints; the order of the record; a line of the call with its three parts; more values that are no
     warning, more iterators, and containers under a name "message"; a finding without a message inside a list.

Run from the repository root:  python3 tests/test_quiet.py
"""
import ast
import contextlib
import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "econometrics" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import _console  # noqa: E402,F401
import _quiet  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


def fresh():
    _quiet._SHOWN.clear()
    _quiet._CAPPED.clear()


def said(fn, *a, **k):
    """(what the call printed, what it returned)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **k)
    return buf.getvalue(), r


def said_or_raised(fn, *a, **k):
    """said(), with an error of the call as the text printed (a check then fails with a FAIL line, not a traceback)."""
    try:
        return said(fn, *a, **k)
    except Exception as e_:  # noqa: BLE001
        return f"raised {type(e_).__name__}: {e_}", None


# ---------------------------------------------------------------- 1. tell() on constructed results
fresh()
res = {"estimate": 1.0, "warnings": ["the sample has 12 rows: the interval is wide."]}
out, back = said(_quiet.tell, res, True, "mod.f")
check("show=True: tell prints nothing and returns the same object", out == "" and back is res, repr(out))
out, back = said(_quiet.tell, res, False, "mod.f")
check("show=False, one text warning: the line of the call and the text after 'WARNING: '",
      out == ("  mod.f (show=False) returned 1 warning:\n"
              "    WARNING: the sample has 12 rows: the interval is wide.\n") and back is res, repr(out))
out, _ = said(_quiet.tell, res, False, "mod.f")
check("the same text from the same function a second time: nothing is printed", out == "", repr(out))
out, _ = said(_quiet.tell, res, False, "mod.g")
check("the same text from another function is printed (the record is per function)",
      out.startswith("  mod.g (show=False) returned 1 warning:\n") and out.count("\n") == 2, repr(out))

fresh()
find = {"level": "notice", "message": "only 8 complete rows", "action": "collect more rows", "code": "few_rows"}
out, _ = said(_quiet.tell, {"warnings": [find, {"level": "warning", "message": "m2", "action": "a2"}]}, False, "mod.f")
check("findings (dicts): level and message, the action, and the code when there is one",
      out == ("  mod.f (show=False) returned 2 warnings:\n"
              "    NOTICE: only 8 complete rows\n      action: collect more rows\n      code: few_rows\n"
              "    WARNING: m2\n      action: a2\n"), repr(out))

fresh()
out, _ = said(_quiet.tell, {"warnings": ["NOTICE: two starts agree.", "WARNING: the fit is at a bound.", "plain"]},
              False, "mod.f")
check("a text that starts with 'NOTICE: ' or 'WARNING: ' is printed as it is; another one after 'WARNING: '",
      out == ("  mod.f (show=False) returned 3 warnings:\n    NOTICE: two starts agree.\n"
              "    WARNING: the fit is at a bound.\n    WARNING: plain\n"), repr(out))

fresh()
tab = pd.DataFrame({"a": [1.0]})
tab.attrs["warnings"] = ["alpha is outside the table"]
out, back = said(_quiet.tell, tab, False, "mod.t")
check("a table: the warnings of attrs['warnings'] are printed and the table is returned",
      out == "  mod.t (show=False) returned 1 warning:\n    WARNING: alpha is outside the table\n" and back is tab,
      repr(out))

fresh()
by = {"hist": [{"level": "notice", "message": "no violation in 250 days", "action": "use a longer sample"}],
      "garch": [], "ewma": ["short sample"]}
out, _ = said(_quiet.tell, {"x": 1}, False, "mod.b", warnings_=by)
check("warnings by name (handed in `warnings_`): the name is in front of each",
      out == ("  mod.b (show=False) returned 2 warnings:\n"
              "    NOTICE: (hist) no violation in 250 days\n      action: use a longer sample\n"
              "    WARNING: (ewma) short sample\n"), repr(out))

fresh()
quiet_results = [{"estimate": 1.0}, {"warnings": []}, {"warnings": None}, None, (1, 2), 3.5, pd.DataFrame({"a": [1]}),
                 pd.Series([1.0])]
outs = [said(_quiet.tell, r, False, "mod.n") for r in quiet_results]
check("results without warnings (no key, empty, None, a tuple, a number, a table without attrs): nothing printed, "
      "the object returned as it is", all(o == "" and b is r for (o, b), r in zip(outs, quiet_results)),
      repr([o for o, _ in outs]))

# the cap: five texts of one kind per function, then one line, then nothing
fresh()
lines = []
for i in range(8):
    o, _ = said(_quiet.tell, {"warnings": [f"skewness {i}.5: report the median too."]}, False, "mod.cap")
    lines.append(o)
check("eight calls with the same sentence and another number: the first five are printed (two lines each)",
      all(lines[i] == f"  mod.cap (show=False) returned 1 warning:\n    WARNING: skewness {i}.5: report the median too.\n"
          for i in range(5)), repr(lines[:5]))
check("the sixth prints one line: five texts of this kind were printed, the next ones are not, where they are, "
      "and the kind with '#' for the number",
      lines[5] == ("  mod.cap (show=False): 5 texts of this kind of warning were printed in full; the next ones are "
                   "not printed in this process and are in result[\"warnings\"]. Kind: skewness #: report the median "
                   "too.\n"), repr(lines[5]))
check("the seventh and the eighth print nothing", lines[6] == "" and lines[7] == "", repr(lines[6:]))
check("that loop printed 11 lines in all", sum(o.count("\n") for o in lines) == 11, sum(o.count("\n") for o in lines))
o, _ = said(_quiet.tell, {"warnings": ["kurtosis 9.1: heavy tails."]}, False, "mod.cap")
check("another kind of warning of the same function is still printed after that",
      o == "  mod.cap (show=False) returned 1 warning:\n    WARNING: kurtosis 9.1: heavy tails.\n", repr(o))
o, _ = said(_quiet.tell, {"warnings": ["skewness 0.5: report the median too.", "skewness 77: report the median too."]},
            False, "mod.cap")
check("a call with one text printed before and one past the five: nothing more is printed", o == "", repr(o))
o, _ = said(_quiet.tell, {"warnings": ["skewness 1.5: report the median too.", "new words here"]}, False, "mod.cap")
check("a call with a text printed before and a new one: the line says how many it returned, how many are printed "
      "below and how many repeat a text printed below or before, and where they all are",
      o == ("  mod.cap (show=False) returned 2 warnings; 1 printed below, 1 repeats a text printed below or before; "
            "all are in result[\"warnings\"]:\n    WARNING: new words here\n"), repr(o))

fresh()
codes = [{"level": "warning", "message": f"words {w}", "action": "act", "code": "same_code"} for w in "abcdefg"]
outs = [said(_quiet.tell, {"warnings": [c]}, False, "mod.code")[0] for c in codes]
check("findings with one code and different words are one kind: five in full, then the line with the code, then "
      "nothing", [o.count("\n") for o in outs] == [4, 4, 4, 4, 4, 1, 0] and outs[5].endswith("Kind: same_code\n"),
      repr(outs[5:]))
fresh()
outs = [said(_quiet.tell, {"warnings": [f"{w} is not a number in the sentence"]}, False, "mod.words")[0]
        for w in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta")]
check("texts with different words and no number are different kinds: all seven are printed",
      [o.count("\n") for o in outs] == [2] * 7, [o.count("\n") for o in outs])
fresh()
long_ = "x" * 100 + " 3 times"
outs = [said(_quiet.tell, {"warnings": [long_.replace("3", str(i))]}, False, "mod.long")[0] for i in range(6)]
check("the kind in the line is cut at 70 characters, with '...'", outs[5].endswith("Kind: " + "x" * 70 + "...\n"),
      repr(outs[5][-90:]))

# a line the output cannot encode
fresh()
raw = io.BytesIO()
stream = io.TextIOWrapper(raw, encoding="ascii", errors="strict", newline="\n")   # "\n" also on Windows
try:
    with contextlib.redirect_stdout(stream):
        back = _quiet.tell({"warnings": ["the bound β̃ → 0"]}, False, "mod.enc")
        stream.flush()
except UnicodeEncodeError:                     # the check below then fails with the empty output
    pass
check("a strict ASCII output: the warning is printed with escapes and the call returns",
      raw.getvalue() == b"  mod.enc (show=False) returned 1 warning:\n    WARNING: the bound \\u03b2\\u0303 \\u2192 0\n",
      repr(raw.getvalue()))

if hasattr(os, "fork"):
    fresh()
    said(_quiet.tell, {"warnings": ["printed in the parent"]}, False, "mod.fork")
    r_, w_ = os.pipe()
    pid = os.fork()
    if pid == 0:                                             # the child: its record starts empty
        os.close(r_)
        o, _ = said(_quiet.tell, {"warnings": ["printed in the parent"]}, False, "mod.fork")
        os.write(w_, (f"{len(_quiet._SHOWN)}|" + o).encode())
        os._exit(0)
    os.close(w_)
    got = os.read(r_, 4096).decode()
    os.waitpid(pid, 0)
    o, _ = said(_quiet.tell, {"warnings": ["printed in the parent"]}, False, "mod.fork")
    check("a process started by fork prints the text again (its record starts empty); the parent does not",
          got == "1|  mod.fork (show=False) returned 1 warning:\n    WARNING: printed in the parent\n" and o == "",
          repr((got, o)))
else:
    check("a process started by fork starts with an empty record (not run here: no os.fork)", True)

# ---------------------------------------------------------------- 2. a call from inside the skill prints nothing
fresh()
src = ("import _quiet\n"
       "def inner(show):\n    return _quiet.tell({'warnings': ['from inner']}, show, 'fake.inner')\n"
       "def outer(show):\n    r = inner(False)\n    return _quiet.tell({'warnings': ['from outer'], 'n': len(r)}, show, "
       "'fake.outer')\n")
# The code below is compiled under file names of a temporary folder, and for these checks that folder stands for the
# scripts folder (_quiet._HERE). The names are not of files that exist in econometrics/scripts: under `coverage run
# --source=econometrics/scripts` a code object named as a missing file there made `coverage json` stop ("No source for
# code") in the CI job that measures coverage, with every test file passing (first form of this file).
import tempfile  # noqa: E402

inside, outside = {}, {}
_real_here = _quiet._HERE
with tempfile.TemporaryDirectory() as _stand_in:
    exec(compile(src, str(Path(_stand_in) / "fake_module_of_the_test.py"), "exec"), inside)        # a file of that folder
    exec(compile(src, str(ROOT / "tests" / "fake_script_of_the_test.py"), "exec"), outside)       # a script of the user
    handed = {}
    exec(compile("def run(estimator):\n    return estimator()\n", str(Path(_stand_in) / "fake_runner_of_the_test.py"),
                 "exec"), handed)
    try:
        _quiet._HERE = _quiet._folder(str(Path(_stand_in) / "x.py"))
        _quiet._IN_SKILL.clear()
        o1, _ = said(inside["outer"], False)
        fresh()
        o2, _ = said(inside["outer"], True)
        fresh()
        o3, _ = said(outside["outer"], False)
        fresh()
        o4, r4 = said(handed["run"], lambda: outside["inner"](False))
    finally:
        _quiet._HERE = _real_here
        _quiet._IN_SKILL.clear()
check("a function of the skill's folder called with show=False calls another with show=False: only the outer one "
      "speaks", o1 == "  fake.outer (show=False) returned 1 warning:\n    WARNING: from outer\n", repr(o1))
check("with show=True outside and show=False inside, nothing is printed by tell", o2 == "", repr(o2))
check("the same two functions in a file outside that folder both speak (they are the user's code)",
      o3 == ("  fake.inner (show=False) returned 1 warning:\n    WARNING: from inner\n"
             "  fake.outer (show=False) returned 1 warning:\n    WARNING: from outer\n"), repr(o3))
check("a function of the user's that a function of the skill's folder calls (an estimator handed to the skill): the "
      "call it makes with show=False has the skill above it, prints nothing and still returns the warning",
      o4 == "" and r4["warnings"] == ["from inner"], repr(o4))

fresh()
typed = {}
exec(compile(src, "<stdin>", "exec"), typed)                      # code typed at the prompt, or passed with -c
here = os.getcwd()
try:
    os.chdir(SCRIPTS)                                             # ... even when the scripts folder is the current one
    o, _ = said(typed["outer"], False)
finally:
    os.chdir(here)
check("code that is not a file (\"<stdin>\") is the user's, also when the current folder is the scripts folder",
      o.count("(show=False) returned 1 warning:") == 2, repr(o))

import bayes  # noqa: E402
import diagnostics  # noqa: E402
import inference  # noqa: E402
import simulation  # noqa: E402

fresh()
kept = []


def _estimator(data):                        # the user's estimator: it calls the skill with show=False, and warns
    r = inference.proportion_ci(3, 40, show=False)
    kept.append(len(r["warnings"]))
    return r["estimate"]


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    o_mc, _ = said(simulation.monte_carlo, lambda g: g.normal(size=5), {"p": _estimator}, R=20, truth=0.075, seed=1,
                   show=False)
check("the real case of that: an estimator handed to simulation.monte_carlo calls inference.proportion_ci with "
      "show=False in each of 20 replications; the warning is returned to it each time and its line is not printed",
      kept == [1] * 20 and "inference.proportion_ci (show=False)" not in o_mc, repr(o_mc[:300]))

fresh()
o_in, r_in = said(inference.proportion_ci, 3, 40, show=False)
check("inference.proportion_ci(3, 40, show=False) called here prints its warning (n p below 10)",
      len(r_in["warnings"]) == 1 and o_in == "  inference.proportion_ci (show=False) returned 1 warning:\n    WARNING: "
      + r_in["warnings"][0] + "\n" and "below 10 (3)" in o_in, repr(o_in))
fresh()
o_out, r_out = said(bayes.beta_binomial, 3, 40, show=False)
check("bayes.beta_binomial(3, 40, show=False) calls it inside and returns no warning of its own: nothing is printed",
      r_out["warnings"] == [] and o_out == "", repr((o_out, r_out["warnings"])))

rng = np.random.default_rng(21228)
two = pd.DataFrame({"a": np.cumsum(rng.normal(size=60)), "b": rng.normal(size=60)})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fresh()
    o_one, t_one = said(diagnostics.stationarity, two["a"], "a", show=False, alpha=0.2)
    fresh()
    o_many, t_many = said(diagnostics.stationarity_many, two, show=False, alpha=0.2)
w_one = t_one.attrs["warnings"]
check("diagnostics.stationarity(show=False, alpha=0.2): the warning of attrs (alpha outside the KPSS table) is printed",
      len(w_one) == 1 and "0.2" in w_one[0]
      and o_one == "  diagnostics.stationarity (show=False) returned 1 warning:\n    WARNING: " + w_one[0] + "\n",
      repr(o_one))
check("diagnostics.stationarity_many(show=False): one line for the call and the warning of each series with its name; "
      "the calls of stationarity inside print nothing",
      o_many == ("  diagnostics.stationarity_many (show=False) returned 2 warnings:\n"
                 f"    WARNING: (a) {t_many['Warnings'][0]}\n    WARNING: (b) {t_many['Warnings'][1]}\n")
      and t_many["Warnings"][0] == w_one[0], repr(o_many))

# ---------------------------------------------------------------- 3. the wiring, read from the source
SCOPE = {
    "backtest": ["purged_kfold_splits", "label_overlap", "bootstrap_sharpe_ci"],
    "bayes": ["beta_binomial", "normal_mean"],
    "causal": ["propensity_score", "dml_sensitivity", "dml_bounds", "rdd", "did_design", "att_gt", "did_imputation",
               "did_compare", "ccc_test", "bacon_decomposition", "twfe_weights", "twfe_covariate_diagnostic",
               "did_single_treated", "did_falsification"],
    "dag": ["adjustment_report"],
    "dependence": ["rank_correlations", "mi_permutation_test"],
    "diagnostics": ["stationarity", "stationarity_many", "endogeneity_test", "iv_report"],
    "did_sensitivity": ["honest_did"],
    "discrete_choice": ["binary_effects", "heckman"],
    "estimation": ["delta_method", "gmm", "lr_test", "emm", "indirect_inference", "sim_bootstrap"],
    "forecasting": ["evaluate", "conformal_intervals"],
    "hte": ["policy_value"],
    "inference": ["describe_dist", "one_sample", "two_sample", "variance_test", "proportion_ci", "proportion_test",
                  "chisq_fit", "normality", "contingency", "nonparametric", "correlation_test"],
    "linear_models": ["quantile_regression"],
    "multivariate": ["var_analysis", "svar_sign", "vecm_fit"],
    "regimes": ["regime_summary"],
    "risk": ["var_garch", "backtest_var", "gpd_fit", "es_backtest"],
    "segments": ["logit_leaf_model"],
    "sequential": ["divergence", "divergence_rate", "sprt_design", "sprt", "peeking_size", "n_for_error",
                   "importance_tail_prob"],
    "simulation": ["monte_carlo"],
    "specification": ["oster", "ovb_bounds", "linear_restriction_test", "prais_winsten"],
    "state_space": ["unobserved_components", "level_change", "kalman_steady_state", "kalman_filter"],
    "systems": ["dynamic_panel"],
    "ts_univariate": ["ts_identify", "detrend", "adf_bootstrap", "sup_wald", "combine_forecasts"],
    "volatility": ["sign_bias_test", "garch_fit", "news_impact"],
}
check("the list of this file has 84 functions in 24 modules (83 until v2.12.40; state_space.level_change since v2.12.41)",
      sum(len(v) for v in SCOPE.values()) == 84 and len(SCOPE) == 24, sum(len(v) for v in SCOPE.values()))


def direct_returns(fn):
    found = []

    def walk(n):
        for c in ast.iter_child_nodes(n):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(c, ast.Return):
                found.append(c)
            walk(c)
    walk(fn)
    return found


def is_tell(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "tell"
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "_quiet")


# the returns that hand tell() keywords, and what each hands (the value as ast.unparse writes it); a function that
# is not here hands none, and each line written here must be the keywords of at least one of the function's returns
KEYWORDS = {
    "diagnostics.stationarity_many": [{"warnings_": "by_series",
                                       "where": "'the column \"Warnings\" of the returned table'", "by_name": "True"}],
    "risk.backtest_var": [{"by_name": "True"}],
    "multivariate.svar_sign": [{}, {"warnings_": "[out['warning']]", "where": "'result[\"warning\"]'"}],
}
# a function without a `show` of its own that hands its keyword arguments, `show` among them, to a listed function
# and returns that result (review r2): what it hands to tell() in the place of `show`
ADAPTERS = {"did_sensitivity": {"honest_did_from": "kwargs.get('show', True)"}}


def wiring(scripts_dir, scope, keywords=None, adapters=None):
    """Problems found in the source: a return of a listed function that does not hand its value to tell with `show`
    and the right name, or hands keywords that are not the ones written above; a call of tell anywhere else; a module
    of the list without the import (or one outside it, or reporting, with it)."""
    keywords = KEYWORDS if keywords is None else keywords
    adapters = ADAPTERS if adapters is None else adapters
    bad = []
    for p in sorted(Path(scripts_dir).glob("*.py")):
        m = p.stem
        tree = ast.parse(p.read_text(encoding="utf-8"))
        imports = any(isinstance(n, ast.Import) and any(a.name == "_quiet" for a in n.names) for n in tree.body)
        if m.startswith("_"):
            continue
        if imports != (m in scope):
            bad.append(f"{m}: import _quiet is {'there' if imports else 'missing'}")
        adapt = adapters.get(m, {})
        listed = set(scope.get(m, [])) | set(adapt)
        tops = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for fn in listed - set(tops):
            bad.append(f"{m}.{fn}: not a function of the module")
        allowed = set()
        for fn in sorted(listed & set(tops)):
            rets = direct_returns(tops[fn])
            second = adapt.get(fn, "show")
            handed = []
            if not rets:
                bad.append(f"{m}.{fn}: no return")
            if any(isinstance(n, ast.Name) and n.id == "show" and isinstance(n.ctx, ast.Store)
                   for n in ast.walk(tops[fn])):
                bad.append(f"{m}.{fn}: `show` is given another value inside the function")
            for r in rets:
                v = r.value
                # the value handed over is the result itself: a name, or a dict written at the return (not a call that
                # makes another object, such as dict(out) or out.copy())
                good = (is_tell(v) and len(v.args) == 3 and isinstance(v.args[0], (ast.Name, ast.Dict))
                        and ast.unparse(v.args[1]) == second
                        and isinstance(v.args[2], ast.Constant) and v.args[2].value == f"{m}.{fn}")
                allowed.add(id(v))
                if not good:
                    bad.append(f"{m}.{fn}: line {r.lineno} does not return _quiet.tell(<value>, {second}, \"{m}.{fn}\")")
                    continue
                kws = {k.arg: ast.unparse(k.value) for k in v.keywords}
                handed.append(kws)
                if kws not in keywords.get(f"{m}.{fn}", [{}]):
                    bad.append(f"{m}.{fn}: line {r.lineno} hands _quiet.tell the keywords {kws}, which this test does "
                               "not have for it")
            for want in keywords.get(f"{m}.{fn}", []):
                if want not in handed:
                    bad.append(f"{m}.{fn}: no return hands _quiet.tell the keywords {want}")
        for n in ast.walk(tree):
            if is_tell(n) and id(n) not in allowed:
                bad.append(f"{m}: line {n.lineno} calls _quiet.tell outside the return of a listed function")
    return bad


problems = wiring(SCRIPTS, SCOPE)
check("each return of the 84 functions hands its value to _quiet.tell with `show` and its own name, and no keyword "
      "but the ones this file writes for three of them; the one adapter hands the `show` of its keyword arguments; "
      "nothing else calls it; the 24 modules import _quiet, reporting and the others do not",
      not problems, "; ".join(problems[:6]))

# the same reading on broken copies must find the break (four ways of breaking it)
import shutil  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    def broken(module, old, new):
        d = Path(tmp) / f"c{len(list(Path(tmp).iterdir()))}"
        shutil.copytree(SCRIPTS, d, ignore=shutil.ignore_patterns("__pycache__"))
        s = (d / f"{module}.py").read_text(encoding="utf-8")
        if old not in s:                 # the line this check breaks was edited: a FAIL line, not a traceback
            return [f"the line to break is not in {module}.py: {old}"] * 9
        (d / f"{module}.py").write_text(s.replace(old, new, 1), encoding="utf-8")
        return wiring(d, SCOPE)

    b1 = broken("inference", 'return _quiet.tell(res, show, "inference.describe_dist")', "return res")
    b2 = broken("inference", 'return _quiet.tell(res, show, "inference.one_sample")',
                'return _quiet.tell(res, show, "inference.describe_dist")')
    b3 = broken("sequential", 'return _quiet.tell(out, show, "sequential.sprt")',
                'return _quiet.tell(out, False, "sequential.sprt")')
    b4 = broken("bayes", "import _quiet\n", "")
    b5 = broken("inference", 'return _quiet.tell(res, show, "inference.normality")',
                'return _quiet.tell(dict(res), show, "inference.normality")')
    b6 = broken("inference", '    return _quiet.tell(res, show, "inference.normality")',
                '    show = True\n    return _quiet.tell(res, show, "inference.normality")')
    check("a return without tell is found", len(b1) == 1 and "inference.describe_dist" in b1[0], b1)
    check("a return with the name of another function is found", len(b2) == 1 and "inference.one_sample" in b2[0], b2)
    check("a return that hands False instead of `show` is found", len(b3) == 1 and "sequential.sprt" in b3[0], b3)
    check("a module of the list without the import is found", b4 == ["bayes: import _quiet is missing"], b4)
    check("a return that hands the helper another object (dict(res)) is found",
          len(b5) == 1 and "inference.normality" in b5[0], b5)
    check("a function that gives `show` another value before its return is found",
          len(b6) == 1 and "inference.normality: `show` is given another value" in b6[0], b6)
    # review r2: the keywords of the call, and the adapter
    b7 = broken("inference", 'return _quiet.tell(res, show, "inference.correlation_test")',
                'return _quiet.tell(res, show, "inference.correlation_test", warnings_=[])')
    b8 = broken("diagnostics", """warnings_=by_series,
                       where='the column "Warnings" of the returned table', by_name=True)""",
                "warnings_=by_series, by_name=True)")
    b9 = broken("diagnostics", """where='the column "Warnings" of the returned table', by_name=True)""",
                """where='result.attrs["warnings"]', by_name=True)""")
    b10 = broken("multivariate", '    return _quiet.tell(out, show, "multivariate.svar_sign")\n',
                 '    return _quiet.tell(out, show, "multivariate.svar_sign", warnings_=[out["warning"]], '
                 'where=\'result["warning"]\')\n')
    b11 = broken("multivariate", """warnings_=[out["warning"]], where='result["warning"]')""",
                 """warnings_=[out["warning"]])""")
    b12 = broken("risk", 'return _quiet.tell(tab, show, "risk.backtest_var", by_name=True)',
                 'return _quiet.tell(tab, show, "risk.backtest_var")')
    b13 = broken("did_sensitivity",
                 'return _quiet.tell(out, kwargs.get("show", True), "did_sensitivity.honest_did_from")', "return out")
    b14 = broken("did_sensitivity",
                 'return _quiet.tell(out, kwargs.get("show", True), "did_sensitivity.honest_did_from")',
                 'return _quiet.tell(out, True, "did_sensitivity.honest_did_from")')
    check("a return that hands the helper an empty list in the place of the warnings (a keyword) is found",
          len(b7) == 1 and "inference.correlation_test" in b7[0] and "keywords" in b7[0], b7)
    check("stationarity_many without the words for the place of its warnings, or with other words, is found",
          len(b8) == 2 and all("diagnostics.stationarity_many" in x for x in b8)
          and len(b9) == 2 and all("diagnostics.stationarity_many" in x for x in b9), (b8, b9))
    check("svar_sign handing its text of \"warning\" on the other path too, or without the words for its place, is "
          "found", len(b10) == 1 and "no return hands" in b10[0] and "multivariate.svar_sign" in b10[0]
          and len(b11) == 2 and all("multivariate.svar_sign" in x for x in b11), (b10, b11))
    check("backtest_var without by_name (its warnings are a dict by model) is found",
          len(b12) == 2 and all("risk.backtest_var" in x for x in b12), b12)
    check("the adapter honest_did_from without tell, or handing True in the place of the `show` of its keyword "
          "arguments, is found",
          len(b13) == 1 and "did_sensitivity.honest_did_from" in b13[0]
          and len(b14) == 1 and "did_sensitivity.honest_did_from" in b14[0], (b13, b14))


def builds_warnings(fn):
    """Whether a function writes a "warnings" entry: the text "warnings" as a key or an index, or a keyword argument
    of that name (its docstring does not count)."""
    doc = fn.body[0].value if (fn.body and isinstance(fn.body[0], ast.Expr)
                               and isinstance(fn.body[0].value, ast.Constant)) else None
    for n in ast.walk(fn):
        if isinstance(n, ast.Constant) and n.value == "warnings" and n is not doc:
            return True
        if isinstance(n, ast.keyword) and n.arg == "warnings":
            return True
    return False


unlisted, listed_without = [], []
for p_ in sorted(SCRIPTS.glob("*.py")):
    if p_.name.startswith("_") or p_.stem == "reporting":
        continue
    for n in ast.parse(p_.read_text(encoding="utf-8")).body:
        if not isinstance(n, ast.FunctionDef) or n.name.startswith("_"):
            continue
        has_show = "show" in [a.arg for a in n.args.args + n.args.kwonlyargs]
        if has_show and builds_warnings(n) and n.name not in SCOPE.get(p_.stem, []):
            unlisted.append(f"{p_.stem}.{n.name}")
        if n.name in SCOPE.get(p_.stem, []) and not has_show:
            listed_without.append(f"{p_.stem}.{n.name}")
# functions that take `show`, name "warnings" in their code and are not in the list, each read: none returns warnings
KNOWN_OTHERS = {}
check("the list of 84 is the code's: every public function with `show` that writes a \"warnings\" entry is in it (or "
      "among the exceptions written here, each with its reason), and every listed function takes `show`",
      sorted(unlisted) == sorted(KNOWN_OTHERS) and not listed_without, (sorted(unlisted), listed_without))

# the docstring of each of the 84 says it, within the 2,500 characters a session reads of a docstring
LONG = ("show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the "
        "skill) prints each returned warning whose text was not yet printed in the process, up to five texts of a kind "
        "(_quiet.py).")
SHORT = "show=False: a warning returned to the script's own call is still printed (_quiet.py)."
no_sentence, n_short = [], 0
for m, fns in SCOPE.items():
    tree = ast.parse((SCRIPTS / f"{m}.py").read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in fns:
            head = " ".join((ast.get_docstring(n, clean=False) or "")[:2500].split())
            if (LONG in head) == (SHORT in head):
                no_sentence.append(f"{m}.{n.name}")
            n_short += SHORT in head
check("the docstring of each of the 84 functions says, within its first 2,500 characters, that show=False does not "
      "silence a warning (the short sentence in the 5 whose Returns block ends too near that mark for the long one)",
      not no_sentence and n_short == 5, (no_sentence[:5], n_short))

# ---------------------------------------------------------------- 4. real functions called with show=False
import dependence  # noqa: E402
import risk  # noqa: E402
import sequential  # noqa: E402
import specification  # noqa: E402
import statsmodels.api as sm  # noqa: E402


def one_line(w):
    return w["message"] if isinstance(w, dict) else w


def same_result(a, b):
    """Whether two results of the same call hold the same things: a table by its values and its attrs, a dict key by
    key (tables inside by their values), a list or a tuple item by item, anything else by what it prints as (so two
    numpy numbers, two dates or two sets that differ are not the same); only an object that prints as its address
    (a fitted model kept in a result) is compared by its type alone."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.equals(b) and repr(sorted(a.attrs.items(), key=str)) == repr(sorted(b.attrs.items(), key=str))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_result(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_result(x, y) for x, y in zip(a, b))
    return repr(a) == repr(b) or " object at 0x" in repr(a)


def real(label, fn, get, *a, **k):
    """Call with show=False twice and with show=True once; check screen and result."""
    fresh()
    with warnings.catch_warnings(record=True) as py:
        warnings.simplefilter("always")
        o1, r1 = said(fn, *a, show=False, **k)
        o2, r2 = said(fn, *a, show=False, **k)
        o3, r3 = said(fn, *a, show=True, **k)
    ws = get(r1)
    flat = [w for v in ws.values() for w in v] if isinstance(ws, dict) else list(ws)
    check(f"{label}: the call returns at least one warning (the case of this test)", len(flat) >= 1, flat)
    check(f"{label}, show=False: the first line names the function and the number of warnings",
          o1.startswith(f"  {label} (show=False) returned {len(flat)} warning" + ("s:" if len(flat) != 1 else ":") + "\n"),
          repr(o1[:120]))
    msgs = [one_line(w) for w in flat]
    check(f"{label}, show=False: each returned warning is on the screen once (a message that two names share, twice)",
          all(o1.count(m) == msgs.count(m) for m in msgs), repr(o1))
    check(f"{label}, show=False: a second identical call prints nothing and returns the same warnings",
          o2 == "" and repr(get(r2)) == repr(ws), repr(o2))
    check(f"{label}, show=True: the line of show=False is not printed, and the three calls return the same result "
          "(a table by its values and attrs, a dict key by key)",
          "(show=False)" not in o3 and repr(get(r3)) == repr(ws) and same_result(r1, r3) and same_result(r1, r2),
          repr(o3[:200]))
    return o1, r1, py


real("inference.describe_dist", inference.describe_dist, lambda r: r["warnings"],
     pd.Series(np.r_[np.exp(rng.normal(size=24)), 400.0], name="income"))
o, r, _ = real("sequential.peeking_size", sequential.peeking_size, lambda r: r["warnings"], 5)
check("sequential.peeking_size: the finding is printed with its level and its action",
      f"    {r['warnings'][0]['level'].upper()}: {r['warnings'][0]['message']}\n      action: "
      f"{r['warnings'][0]['action']}\n" in o, repr(o))
import state_space  # noqa: E402
_lc_y = pd.Series(100 + np.cumsum(np.random.default_rng(41).normal(0, 0.3, 60)) + np.random.default_rng(42).normal(0, 1, 60),
                  index=pd.period_range("2020-01", periods=60, freq="M"))
o, r, _ = real("state_space.level_change", state_space.level_change, lambda r: r["warnings"], _lc_y, "2024-11", "2024-12")
check("state_space.level_change (v2.12.41; two neighbouring months): the notice that the data say little of that change is "
      "printed with its level and its action",
      f"    NOTICE: {r['warnings'][0]['message']}\n      action: {r['warnings'][0]['action']}\n" in o
      and r["warnings"][0]["message"].startswith("the data removed "), repr(o))
few = pd.DataFrame({"x": rng.normal(size=8), "y": rng.normal(size=8)})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    o, r, _ = real("dependence.rank_correlations", dependence.rank_correlations, lambda t: t.attrs["warnings"], few)
check("dependence.rank_correlations (8 rows): the notice of the table's attrs is printed as a NOTICE",
      "    NOTICE: x ~ y: only 8 complete rows" in o, repr(o))
days = pd.bdate_range("2024-01-01", periods=300)
ret = pd.Series(rng.normal(0, 0.01, 300), days)
never = {"wide": pd.Series(0.5, days), "wider": pd.Series(0.9, days)}                # a VaR no return reaches
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    o, r, _ = real("risk.backtest_var", risk.backtest_var, lambda t: t.attrs["warnings"], ret, never)
check("risk.backtest_var (no violation in two models): each model's notice has the model's name in front",
      "    NOTICE: (wide) " in o and "    NOTICE: (wider) " in o, repr(o))
X = pd.DataFrame({"d": rng.normal(size=120), "c": rng.normal(size=120)})
yv = 1.0 + 0.5 * X["d"] + 0.8 * X["c"] + rng.normal(size=120)
m0 = sm.OLS(yv, sm.add_constant(X[["d"]])).fit()
m1 = sm.OLS(yv.iloc[:100], sm.add_constant(X.iloc[:100])).fit()                     # another sample: a warning
o, r, py = real("specification.oster", specification.oster, lambda r: r["warnings"], m0, m1, "d")
texts = [str(w.message) for w in py]
check("specification.oster still passes each warning to warnings.warn as well, at each of the three calls",
      all(texts.count(w) == 3 for w in r["warnings"]), texts[:3])

# ---------------------------------------------------------------- 5. after the first review
fresh()
seven = {"warnings": [f"skewness {i}.5: report the median too." for i in range(7)]}
o, _ = said(_quiet.tell, seven, False, "mod.one")
check("ONE call with seven texts of one kind: the line says 7 returned, 5 printed below and 2 not printed, the first "
      "five are in full, and one line of the kind follows",
      o == ("  mod.one (show=False) returned 7 warnings; 5 printed below, 2 not printed (past the 5 texts of a kind); "
            "all are in result[\"warnings\"]:\n"
            + "".join(f"    WARNING: skewness {i}.5: report the median too.\n" for i in range(5))
            + "  mod.one (show=False): 5 texts of this kind of warning were printed in full; the next ones are not "
              "printed in this process and are in result[\"warnings\"]. Kind: skewness #: report the median too.\n"),
      repr(o))
fresh()
o, _ = said(_quiet.tell, {"warnings": ["said twice", "said twice", "said once"]}, False, "mod.twice")
check("the same text twice in one call is printed once, and the line says that one repeats a text printed below or "
      "before (it does not say 'already printed': the text is in the lines below)",
      o == ("  mod.twice (show=False) returned 3 warnings; 2 printed below, 1 repeats a text printed below or before; "
            "all are in result[\"warnings\"]:\n    WARNING: said twice\n    WARNING: said once\n"), repr(o))

fresh()
t7 = pd.DataFrame({"a": [1.0]})
t7.attrs["warnings"] = [f"the fit of window {i} did not converge" for i in range(6)]
o, _ = said(_quiet.tell, t7, False, "mod.where")
o2, _ = said(_quiet.tell, {"x": 1}, False, "mod.where2", warnings_=[f"gap of {i} rows" for i in range(6)])
o3, _ = said(_quiet.tell, {"x": 1}, False, "mod.where3", warnings_=[f"gap of {i} rows" for i in range(6)],
             where='the column "Warnings" of the returned table')
check("where the rest is: result.attrs[\"warnings\"] for a table, 'the returned object' for warnings handed in, and "
      "the words given in `where` (in the line of the call and in the line of the kind)",
      o.count('and are in result.attrs["warnings"]. Kind: ') == 1 and o.count('all are in result.attrs["warnings"]:') == 1
      and o2.count("and are in the returned object. Kind: ") == 1 and o2.count("all are in the returned object:") == 1
      and o3.count('and are in the column "Warnings" of the returned table. Kind: ') == 1
      and o3.count('all are in the column "Warnings" of the returned table:') == 1, repr((o, o2, o3)))

# the kind: what is a number
KINDS = (("the bound is -0.25, as set", "the bound is 3.5, as set"),
         ("rejects (p = 1.93e-05, 4 lags)", "rejects (p = 0.03, 12 lags)"),
         ("the p-value is 2e-16. Read it with care", "the p-value is 0.04. Read it with care"),
         ("95% of the rows", "7.5% of the rows"),
         ("fences [-0.92, 2.97] (1 beyond 3 IQR)", "fences [1, 1e+03] (10 beyond 3 IQR)"),
         ("1,234 rows on 2025-01-31", "87 rows on 2024-12-01"),
         ("the shift is +0.5, as set", "the shift is -0.5, as set"))
check("one sentence with other numbers is one kind: a negative number, scientific notation, a number before a comma "
      "or a full stop, a percentage, thousands with a comma, a date, a plus sign and a minus sign",
      all(_quiet._NUM.sub("#", a) == _quiet._NUM.sub("#", b) for a, b in KINDS),
      [(_quiet._NUM.sub("#", a), _quiet._NUM.sub("#", b)) for a, b in KINDS if _quiet._NUM.sub("#", a) != _quiet._NUM.sub("#", b)])
check("the punctuation after a number is not part of it, and a digit inside a name is not a number",
      _quiet._NUM.sub("#", "p = 0.03, 4 lags.") == "p = #, # lags."
      and _quiet._NUM.sub("#", "x1 ~ x2: lag10 of sigma2.level in v2.12.28 has 8 rows") == "x1 ~ x2: lag10 of sigma2.level in v2.12.28 has # rows",
      (_quiet._NUM.sub("#", "p = 0.03, 4 lags."), _quiet._NUM.sub("#", "x1 ~ x2: lag10 of sigma2.level in v2.12.28 has 8 rows")))
fresh()
pairs = {"warnings": [{"level": "notice", "message": f"x{i} ~ x{j}: only 8 complete rows", "action": "collect more"}
                      for i in range(1, 7) for j in range(i + 1, 7)]}
o, _ = said(_quiet.tell, pairs, False, "mod.names")
check("fifteen notices that name pairs of columns x1 to x6: names that end in digits are different kinds, and all "
      "fifteen are printed", o.count("    NOTICE: x") == 15 and "texts of this kind" not in o
      and o.startswith("  mod.names (show=False) returned 15 warnings:\n"), repr(o[:300]))
fresh()
outs = [said(_quiet.tell, {"warnings": [f"rejects (p = {p_}, 4 lags)"]}, False, "mod.sci")[0]
        for p_ in ("0.03", "1.9e-05", "0.5", "2e-16", "0.011", "4.4e-08", "0.2")]
check("seven texts of one sentence, with p-values in decimal and in scientific notation: five in full, one line of "
      "the kind, then nothing (they are one kind, not two)",
      [x.count("\n") for x in outs] == [2, 2, 2, 2, 2, 1, 0] and outs[5].endswith("Kind: rejects (p = #, # lags)\n"),
      repr(outs[5:]))

# warnings by name
fresh()
models = {f"m{i}": [{"level": "notice", "message": "no violation in 300 days", "action": "use a longer sample"}]
          for i in range(7)}
o, _ = said(_quiet.tell, {"x": 1}, False, "mod.byname", warnings_=models)
check("warnings by name, seven models with the same message in one call: every model is named (the name is part of "
      "the kind), under a line that says 7",
      o.startswith("  mod.byname (show=False) returned 7 warnings:\n")
      and all(f"    NOTICE: (m{i}) no violation in 300 days\n" in o for i in range(7)) and "texts of this kind" not in o,
      repr(o))
fresh()
outs = [said(_quiet.tell, {"x": 1}, False, "mod.byname5", warnings_={"gdp": [f"{i} missing value(s) inside the series"]})[0]
        for i in range(1, 8)]
check("one name with other numbers in seven calls: that name has its own five, and the line of the kind names it",
      [x.count("\n") for x in outs] == [2, 2, 2, 2, 2, 1, 0]
      and outs[5].endswith("Kind: (gdp) # missing value(s) inside the series\n"), repr(outs[5:]))
fresh()
o, _ = said(_quiet.tell, {"x": 1}, False, "mod.label", warnings_={"hist": ["NOTICE: the start did not converge"]})
check("a text with its own label kept by name: the label, then the name, then the text",
      o == "  mod.label (show=False) returned 1 warning:\n    NOTICE: (hist) the start did not converge\n", repr(o))
fresh()
outs = [said(_quiet.tell, {"warnings": [f"NOTICE: the default start stopped {i}.5 below the best start"]}, False,
             "mod.lab")[0] for i in range(6)]
sys.path.insert(0, str(ROOT / "tools"))
import answer_audit  # noqa: E402

check("the line of a kind whose texts carry their own label does not repeat the label, so the audit tool's pattern "
      "for a warning line matches the five texts and not that line",
      outs[5] == ("  mod.lab (show=False): 5 texts of this kind of warning were printed in full; the next ones are not "
                  "printed in this process and are in result[\"warnings\"]. Kind: the default start stopped # below "
                  "the best start\n")
      and not answer_audit._LABEL.search(outs[5]) and all(answer_audit._LABEL.search(x.partition("\n")[2]) for x in outs[:5]),
      repr(outs[5]))

# values that are not a list of texts or findings
fresh()
odd = {"a lone text": ("alone", ["    WARNING: alone\n"]),
       "a lone finding": ({"level": "notice", "message": "m", "action": "a"}, ["    NOTICE: m\n", "      action: a\n"]),
       "a tuple": (("t1", "t2"), ["    WARNING: t1\n", "    WARNING: t2\n"]),
       "a numpy array": (np.array(["n1", "n2"]), ["    WARNING: n1\n", "    WARNING: n2\n"]),
       "a pandas Series": (pd.Series(["s1", "s2"]), ["    WARNING: s1\n", "    WARNING: s2\n"]),
       "a number": (7, ["    WARNING: 7\n"]),
       "a finding with level None": ([{"level": None, "message": "lv", "action": "a"}],
                                     ["    WARNING: lv\n", "      action: a\n"]),
       "a lone text under a name": ({"k": "under a name"}, ["    WARNING: (k) under a name\n"])}
got = {}
for label, (value, lines) in odd.items():
    res_ = {"warnings": value}
    o, back = said(_quiet.tell, res_, False, f"mod.odd{len(got)}")
    got[label] = (back is res_ and o.partition("\n")[2] == "".join(lines) and "stopped the printing" not in o, o)
check("warnings that are a lone text, a lone finding, a tuple, an array, a Series, a number, a finding with level "
      "None, a lone text under a name: each is printed as its warnings, and the result is returned",
      all(v[0] for v in got.values()), {k: v[1] for k, v in got.items() if not v[0]})
fresh()
two = [{"level": "warning", "message": "weak check", "action": "spread 0.2"},
       {"level": "warning", "message": "weak check", "action": "spread 0.7"}]
o, _ = said(_quiet.tell, {"warnings": two}, False, "mod.action")
check("two findings with one message and two actions are two texts: both are printed",
      o.count("    WARNING: weak check\n") == 2 and "action: spread 0.2" in o and "action: spread 0.7" in o, repr(o))


class _Bad:
    def __str__(self):
        raise RuntimeError("no text")


fresh()
res_ = {"warnings": [_Bad()], "estimate": 2.0}
try:
    o, back = said(_quiet.tell, res_, False, "mod.bad")
except RuntimeError as e_:                      # the error reached the caller: the check below fails
    o, back = f"raised {e_}", None
check("an error while a warning is printed does not reach the caller: one line says that an error stopped the "
      "printing and where the warnings are, and the result is returned",
      back is res_ and o == ("  mod.bad (show=False): an error (RuntimeError) stopped the printing of its warnings; "
                             "they are in the returned object\n"), repr(o))

fresh()
shows = {}
for label, value in (("1", 1), ("numpy True", np.True_), ("a text", "yes"), ("0", 0), ("None", None),
                     ("numpy False", np.False_)):
    fresh()
    shows[label] = said(_quiet.tell, {"warnings": ["w"]}, value, "mod.show")[0]
check("`show` is read as the functions read it: 1, a numpy True and a text print nothing here; 0, None and a numpy "
      "False print the warning",
      [shows[k] == "" for k in ("1", "numpy True", "a text")] == [True] * 3
      and all(shows[k] == "  mod.show (show=False) returned 1 warning:\n    WARNING: w\n" for k in ("0", "None", "numpy False")),
      shows)


class _NoCodec:
    """An output whose `encoding` is not the name of a codec and that cannot write an arrow."""
    encoding = "not-a-codec"

    def __init__(self):
        self.lines = []

    def write(self, text):
        text.encode("ascii")
        self.lines.append(text)

    def flush(self):
        pass


fresh()
nc = _NoCodec()
try:
    with contextlib.redirect_stdout(nc):
        back = _quiet.tell({"warnings": ["x \u2192 y"]}, False, "mod.codec")
except (LookupError, UnicodeEncodeError):       # the check below then fails with what was written
    pass
check("an output whose encoding is not a codec: the line is printed with ASCII escapes and the call returns",
      "".join(nc.lines) == "  mod.codec (show=False) returned 1 warning:\n    WARNING: x \\u2192 y\n", nc.lines)

with tempfile.TemporaryDirectory() as _t:
    real_dir = Path(_t) / "real"
    real_dir.mkdir()
    try:
        os.symlink(real_dir, Path(_t) / "link", target_is_directory=True)
        linked = True
    except (OSError, NotImplementedError, AttributeError):          # Windows without the right to make links
        linked = False
    if linked:
        check("a folder reached through a link is the folder itself for the test of an inner call",
              _quiet._folder(str(Path(_t) / "link" / "m.py")) == _quiet._folder(str(real_dir / "m.py")))
    else:
        check("a folder reached through a link is the folder itself (not run here: no link could be made)", True)

import multivariate  # noqa: E402

g = np.random.default_rng(1)
e_ = g.multivariate_normal([0, 0], [[1, -0.8], [-0.8, 1]], size=300)
y_ = np.zeros((300, 2))
for t_ in range(1, 300):
    y_[t_] = 0.3 * y_[t_ - 1] + e_[t_]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _, va = said(multivariate.var_analysis, pd.DataFrame(y_, columns=["a", "b"]), show=False)
    fresh()
    o_sv, r_sv = said(multivariate.svar_sign, va["results"], {"s1": {"a": 1, "b": 1}, "s2": {"a": 1, "b": 1}},
                      draws=300, show=False)
check("multivariate.svar_sign with restrictions no rotation satisfies (review r1): the text it returns under "
      "\"warning\" is printed with show=False, as with show=True",
      r_sv["accepted"] == 0 and "warnings" not in r_sv
      and o_sv == "  multivariate.svar_sign (show=False) returned 1 warning:\n    WARNING: " + r_sv["warning"] + "\n",
      repr(o_sv))

# ---------------------------------------------------------------- 6. after the second review
import causal  # noqa: E402
import did_sensitivity  # noqa: E402

# the adapter without a `show` of its own (it hands its keyword arguments to honest_did)
pan = pd.read_csv(ROOT / "tests" / "data" / "did_v250_panel.csv")
HD = dict(restriction="smoothness", M=[0.0])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fresh()
    o_u, u_ = said(causal.att_gt, pan, "id", "t", "y", "g", control="notyet", base_period="universal", n_boot=199,
                   seed=1, show=False)
    fresh()
    o_a, r_a = said(did_sensitivity.honest_did_from, u_, show=False, **HD)
    o_b, r_b = said(did_sensitivity.honest_did_from, u_, show=False, **HD)
    o_c, r_c = said(did_sensitivity.honest_did_from, u_, **HD)
    o_d, r_d = said(did_sensitivity.honest_did_from, u_, show=True, **HD)
w_u = u_["warnings"]
head_u = f"  causal.att_gt (show=False) returned {len(w_u)} warning" + ("s:" if len(w_u) != 1 else ":") + "\n"
plain_u = all(isinstance(w, str) and not w.startswith(("NOTICE: ", "WARNING: ")) for w in w_u)
check("causal.att_gt, the call made here to build the input of the adapter (review r3: it returned a warning and "
      "this file did not read what it printed): with show=False the line of the call and each warning it returns, "
      "once (the whole output, when its warnings are plain texts)",
      len(w_u) >= 1 and o_u.startswith(head_u) and all(o_u.count(one_line(w)) == 1 for w in w_u)
      and (not plain_u or o_u == head_u + "".join(f"    WARNING: {w}\n" for w in w_u)), repr(o_u))
w_a = r_a["warnings"]
n_a = len(w_a)
check("did_sensitivity.honest_did_from: the call of this test returns a warning (the case of the review: one, with "
      "the versions of the container)", n_a >= 1, w_a)
check("honest_did_from with show=False among its keyword arguments prints the warnings it returns, each once and "
      "under its own name (the call of honest_did inside it prints nothing); a second identical call prints nothing",
      n_a >= 1 and o_a.startswith(f"  did_sensitivity.honest_did_from (show=False) returned {n_a} warning"
                                  + ("s:" if n_a != 1 else ":") + "\n")
      and all(o_a.count(one_line(w)) == 1 for w in w_a) and "did_sensitivity.honest_did (show=False)" not in o_a
      and o_b == "", repr(o_a))
labelled = [x for x in o_c.splitlines() if "WARNING" in x or "NOTICE" in x]
check("honest_did_from without `show` and with show=True: what honest_did prints is printed, with its warnings, and "
      "the line of show=False is not; the four calls return the same result",
      o_c == o_d and len(labelled) >= 1 and "(show=False)" not in o_c
      and same_result(r_a, r_b) and same_result(r_a, r_c) and same_result(r_a, r_d), repr(labelled))
ad = " ".join((did_sensitivity.honest_did_from.__doc__ or "")[:2500].split())
check("the docstring of honest_did_from says it, within its first 2,500 characters",
      "with show=False among them, this function prints the warnings it returns (v2.12.28, _quiet.py)." in ad, ad[-200:])

# a model or a series called "message"
fresh()
o1, _ = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.msg", warnings_={"message": [], "other": []}, by_name=True)
o2, _ = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.msg", by_name=True,
                       warnings_={"message": ["w of message"], "other": ["w of other"]})
fresh()
o3, _ = said(_quiet.tell, {"warnings": {"level": "notice", "message": "alone", "action": "act"}}, False, "mod.msg")
fresh()
lone = {"message": "the text of the model called message", "other": "the text of the other"}
o4, _ = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.msg", warnings_=lone, by_name=True)
fresh()
o5, _ = said(_quiet.tell, {"x": 1}, False, "mod.msg", warnings_={"message": [], "other": []})
o6, _ = said(_quiet.tell, {"x": 1}, False, "mod.msg", warnings_={"message": ["w of message"], "other": ["w of other"]})
o7 = {}
for k_, v_ in {"an array": np.array(["w of message"]), "a set": {"w of message"},
               "a Series": pd.Series(["w of message"])}.items():
    fresh()
    o7[k_] = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.msg",
                            warnings_={"message": v_, "other": ["w of other"]})[0]
fresh()
gen_m = (x for x in ["w of message"])
o8, _ = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.msg", warnings_={"message": gen_m, "other": ["w of other"]})
check("warnings by name with a name \"message\": a function that says by_name is read by name (nothing printed "
      "without a warning; each name's warning under its name, a lone text under that name too), and a dict with a "
      "text as its \"message\" that no function declared as by name is still one finding",
      o1 == "" and o2 == ("  mod.msg (show=False) returned 2 warnings:\n    WARNING: (message) w of message\n"
                          "    WARNING: (other) w of other\n")
      and o3 == "  mod.msg (show=False) returned 1 warning:\n    NOTICE: alone\n      action: act\n"
      and o4 == ("  mod.msg (show=False) returned 2 warnings:\n    WARNING: (message) the text of the model called "
                 "message\n    WARNING: (other) the text of the other\n"), repr((o1, o2, o3, o4)))
check("the same dict by name from a function that does not say by_name: a \"message\" that is a list is a name, not "
      "the message of one finding (nothing printed without a warning; each name's warning under its name); so is "
      "one that is an array, a set or a Series, and one that is a generator is not read (the line of the error, and "
      "the generator is left whole)",
      o5 == "" and o6 == o2 and all(v == o2 for v in o7.values())
      and o8 == ("  mod.msg (show=False): an error (TypeError) stopped the printing of its warnings; they are in the "
                 "returned object\n") and list(gen_m) == ["w of message"], repr((o5, o6, o7, o8)))
g2 = np.random.default_rng(1)
days2 = pd.bdate_range("2020-01-01", periods=300)
ret2 = pd.Series(g2.normal(0, 0.01, 300), days2)
var_ok = ret2.rolling(50).std().bfill() * 2.33
two = pd.DataFrame({"message": np.cumsum(g2.normal(size=80)), "calls": g2.normal(size=80)})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fresh()
    o_m0, t_m0 = said(risk.backtest_var, ret2, {"message": var_ok, "other": var_ok}, show=False)
    fresh()
    o_m1, t_m1 = said(risk.backtest_var, ret2, {"message": pd.Series(0.5, days2), "other": pd.Series(0.9, days2)},
                      show=False)
    fresh()
    o_s0, t_s0 = said(diagnostics.stationarity_many, two, show=False)
    fresh()
    o_s1, t_s1 = said(diagnostics.stationarity_many, two, show=False, alpha=0.2)
clean_s0 = all(x == "" for x in t_s0["Warnings"])
check("the cases of this test: backtest_var with a model called \"message\", once without a warning and once with "
      "one for each model; stationarity_many with a column of that name and a warning for each series",
      [len(v) for v in t_m0.attrs["warnings"].values()] == [0, 0]
      and [len(v) for v in t_m1.attrs["warnings"].values()] == [1, 1] and all(bool(x) for x in t_s1["Warnings"]),
      (t_m0.attrs["warnings"], list(t_s1["Warnings"])))
check("risk.backtest_var with a model called \"message\": a call without a warning prints nothing, and with one for "
      "each model each is printed under its name",
      o_m0 == "" and o_m1.startswith("  risk.backtest_var (show=False) returned 2 warnings:\n")
      and "    NOTICE: (message) " in o_m1 and "    NOTICE: (other) " in o_m1, repr((o_m0, o_m1[:300])))
check("diagnostics.stationarity_many with a column called \"message\": a call without a warning prints nothing (no "
      "line 'WARNING: []' in any case), and with one for each series each is printed under its name",
      (o_s0 == "") == clean_s0 and "WARNING: []" not in o_s0 and "WARNING: [" not in o_s1
      and o_s1.startswith("  diagnostics.stationarity_many (show=False) returned ")
      and "    WARNING: (message) alpha = 0.2" in o_s1 and "    WARNING: (calls) alpha = 0.2" in o_s1,
      repr((clean_s0, o_s0, o_s1[:300])))
fresh()
six = pd.DataFrame({f"s{i}": np.cumsum(g2.normal(size=60)) for i in range(2)})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    outs = [said(diagnostics.stationarity_many, six, show=False, alpha=a_)[0] for a_ in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)]
check("stationarity_many called six times with another alpha (a real call): the sixth prints, for each series, the "
      "line of the kind with the words for where the warnings are",
      outs[5].count('are in the column "Warnings" of the returned table. Kind: (s') == 2
      and outs[0].startswith("  diagnostics.stationarity_many (show=False) returned ")
      and all(f"    WARNING: (s{i}) alpha = 0.2" in outs[0] for i in range(2)), repr(outs[5][:400]))

# what is no warning, and what is not read
fresh()
empties = {"an empty text": "", "empty bytes": b"", "0": 0, "False": False, "0.0": 0.0, "NaN": float("nan"),
           "a numpy NaN": np.float64("nan"), "an empty dict": {}, "an empty tuple": (), "an empty array": np.array([]),
           "an empty list": [], "None": None, "a name with nothing": {"hist": ""}, "a name with an empty dict": {"hist": {}},
           "a numpy zero": np.int64(0), "a 0-d array of zero": np.array(0.0), "a numpy False": np.bool_(False)}
got = {k: said_or_raised(_quiet.tell, {"warnings": v}, False, "mod.empty")[0] for k, v in empties.items()}
check("None, an empty text or container, a zero, a False and a NaN where the warnings are kept are no warning (a numpy "
      "zero, a 0-d array of zero and a numpy False too): nothing is printed",
      len(got) == 17 and all(v == "" for v in got.values()), {k: v for k, v in got.items() if v})
fresh()
gen = (x for x in ["from a generator 1", "from a generator 2"])
o, back = said_or_raised(_quiet.tell, {"warnings": gen}, False, "mod.gen")
left = list(back["warnings"]) if isinstance(back, dict) else None
its = {"a list iterator": iter(["i1", "i2"]), "a map": map(str, ["i1", "i2"]), "a text stream": io.StringIO("i1\ni2\n")}
its_out = {k: said_or_raised(_quiet.tell, {"warnings": v}, False, "mod.gen")[0] for k, v in its.items()}
its_left = {k: [x.strip() for x in v] for k, v in its.items()}
gen_n = (x for x in ["under a name"])
o_n, _ = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.gen", warnings_={"m1": gen_n}, by_name=True)
not_read = ("  mod.gen (show=False): an error (TypeError) stopped the printing of its warnings; they are in the "
            "returned object\n")
check("warnings kept in an iterator are not read (reading would empty it for the caller): one line says that an error "
      "stopped the printing, and the iterator still has its two texts; the same for a list iterator, a map and a "
      "text stream, and for a generator kept under a name of a dict by name",
      o == not_read and left == ["from a generator 1", "from a generator 2"]
      and len(its_out) == 3 and all(v == not_read for v in its_out.values())
      and all(v == ["i1", "i2"] for v in its_left.values()) and o_n == not_read and list(gen_n) == ["under a name"],
      (o, left, its_out, its_left, o_n))
fresh()
o, _ = said_or_raised(_quiet.tell, {"warnings": {"hist": {"h1": ["w"]}}}, False, "mod.nested")
o2, _ = said_or_raised(_quiet.tell, {"warnings": b"abc"}, False, "mod.bytes")
o3, _ = said_or_raised(_quiet.tell, {"warnings": [{"level": "notice", "action": "act"}]}, False, "mod.nomsg")
check("a dict under a name that is not a finding is printed as it is written, not as an empty warning; bytes are one "
      "warning, not one for each byte; a finding without a message inside a list is printed as it is written too",
      o == "  mod.nested (show=False) returned 1 warning:\n    WARNING: (hist) {'h1': ['w']}\n"
      and o2 == "  mod.bytes (show=False) returned 1 warning:\n    WARNING: b'abc'\n"
      and o3 == ("  mod.nomsg (show=False) returned 1 warning:\n    NOTICE: {'level': 'notice', 'action': 'act'}\n"
                 "      action: act\n"), repr((o, o2, o3)))


class _BadIter:
    def __iter__(self):
        raise RuntimeError("cannot be read")


class _Closed:
    encoding = "utf-8"

    def write(self, text):
        raise ValueError("I/O operation on closed file")

    def flush(self):
        pass


fresh()
res_ = {"warnings": _BadIter(), "estimate": 2.0}
o, back = said_or_raised(_quiet.tell, res_, False, "mod.badread")
check("an error while the warnings are READ does not reach the caller either: the same line, and the result is "
      "returned",
      back is res_ and o == ("  mod.badread (show=False): an error (RuntimeError) stopped the printing of its warnings; "
                             "they are in the returned object\n"), repr(o))
fresh()
res_ = {"warnings": ["w"], "estimate": 2.0}
try:
    with contextlib.redirect_stdout(_Closed()):
        back = _quiet.tell(res_, False, "mod.closed")
except Exception as e_:  # noqa: BLE001
    back = f"raised {type(e_).__name__}: {e_}"
check("an output that cannot be written to (a closed file): the line of the error cannot be printed either, and the "
      "call still returns the result", back is res_, repr(back))


class _FailsOn:
    """An output that fails once, when a text with a given word is written; what was written before it stays."""
    encoding = "utf-8"

    def __init__(self, word):
        self.word, self.failed, self.text = word, False, ""

    def write(self, text):
        if self.word in text and not self.failed:
            self.failed = True
            raise OSError("the output failed")
        self.text += text

    def flush(self):
        pass


fresh()
res_ = {"warnings": ["the first text of the call", "the second text of the call"], "estimate": 2.0}
bad_out = _FailsOn("second text")
try:
    with contextlib.redirect_stdout(bad_out):
        _quiet.tell(res_, False, "mod.order")
    o_again, _ = said(_quiet.tell, res_, False, "mod.order")
except Exception as e_:  # noqa: BLE001
    o_again = f"raised {type(e_).__name__}: {e_}"
check("the texts are recorded after they were printed (review r3): when the output fails at the second warning of a "
      "call, the first is on the screen and the line of the error follows, and the next call prints both",
      bad_out.text == ("  mod.order (show=False) returned 2 warnings:\n    WARNING: the first text of the call\n"
                       "  mod.order (show=False): an error (OSError) stopped the printing of its warnings; they are in "
                       "the returned object\n")
      and o_again == ("  mod.order (show=False) returned 2 warnings:\n    WARNING: the first text of the call\n"
                      "    WARNING: the second text of the call\n"), repr((bad_out.text, o_again)))

# the line of the call: singular and plural of the part that repeats
fresh()
said(_quiet.tell, {"warnings": ["first text"]}, False, "mod.rep")
o, _ = said(_quiet.tell, {"warnings": ["first text", "second text", "second text", "first text"]}, False, "mod.rep")
fresh()
o3p, _ = said(_quiet.tell, {"warnings": [f"value {i} is too low" for i in (1, 2, 3, 4, 5, 6, 7, 1, 1)]}, False, "mod.rep3")
check("a call with one new text, the same text again and two of a text printed by an earlier call: '1 printed below, "
      "3 repeat a text printed below or before'; and a call with seven texts of one kind and the first of them "
      "twice more: the three parts in one line, with the plural, and the line of the kind",
      o == ("  mod.rep (show=False) returned 4 warnings; 1 printed below, 3 repeat a text printed below or before; all "
            "are in result[\"warnings\"]:\n    WARNING: second text\n")
      and o3p == ("  mod.rep3 (show=False) returned 9 warnings; 5 printed below, 2 repeat a text printed below or "
                  "before, 2 not printed (past the 5 texts of a kind); all are in result[\"warnings\"]:\n"
                  "    WARNING: value 1 is too low\n    WARNING: value 2 is too low\n    WARNING: value 3 is too low\n"
                  "    WARNING: value 4 is too low\n    WARNING: value 5 is too low\n"
                  "  mod.rep3 (show=False): 5 texts of this kind of warning were printed in full; the next ones are not "
                  "printed in this process and are in result[\"warnings\"]. Kind: value # is too low\n"),
      repr((o, o3p)))

# the kind: names, percent, labels
check("a digit after an underscore or after a capital letter is part of a name (lag_1, HC3, AR1), and a percent sign "
      "is not part of the number: '5% of the rows' and '5 of the rows' are two kinds",
      _quiet._NUM.sub("#", "lag_1 and HC3 with AR1 on 3 rows") == "lag_1 and HC3 with AR1 on # rows"
      and _quiet._NUM.sub("#", "5% of the rows") == "#% of the rows" and _quiet._NUM.sub("#", "5 of the rows") == "# of the rows",
      (_quiet._NUM.sub("#", "lag_1 and HC3 with AR1 on 3 rows"), _quiet._NUM.sub("#", "5% of the rows")))
fresh()
ints = {"warnings": [{"level": "notice", "message": f"{i} ~ {j}: only 8 complete rows", "action": "collect more"}
                     for i in range(6) for j in range(i + 1, 6)]}
o, _ = said(_quiet.tell, ints, False, "mod.intnames")
check("the limit the texts state: names that are numbers (the labels 0 to 5 of a table built from an array) are one "
      "kind: of fifteen notices five are printed, and the line of the call says that ten are not",
      o.startswith("  mod.intnames (show=False) returned 15 warnings; 5 printed below, 10 not printed (past the 5 texts "
                   "of a kind); all are in result[\"warnings\"]:\n") and o.count("    NOTICE: ") == 5
      and o.endswith("Kind: # ~ #: only # complete rows\n"), repr(o[:200]))
fresh()
many = {f"series{i:03d}": ["alpha = 0.2 is outside the range of the table"] for i in range(300)}
o, _ = said_or_raised(_quiet.tell, {"x": 1}, False, "mod.many", warnings_=many, by_name=True)
check("what the texts state about warnings by name: one call prints the warnings of every name, however many (300 "
      "names with one warning each: 301 lines, and no line of a kind)",
      o.count("\n") == 301 and "texts of this kind" not in o, o.count("\n"))
fresh()
outs = [said(_quiet.tell, {"warnings": [f"WARNING: the fit stopped {i}.5 below, see the WARNING: line of step {i}"]},
             False, "mod.lab2")[0] for i in range(6)]
check("the line of a kind whose texts carry the label WARNING: (as volatility.garch_fit's do), twice in the text: no "
      "label is left in it, so the audit tool does not read it as a warning line",
      outs[5].endswith("Kind: the fit stopped # below, see the line of step #\n")
      and not answer_audit._LABEL.search(outs[5]) and outs[0].startswith("  mod.lab2 (show=False) returned 1 warning:\n"
                                                                         "    WARNING: the fit stopped 0.5 below"),
      repr(outs[5]))

# the docstrings that say more than the common sentence
for fn_ in (specification.oster, specification.ovb_bounds):
    d_ = " ".join((fn_.__doc__ or "").split())
    check(f"the docstring of specification.{fn_.__name__} says that show=False is its default, so a call that does not "
          "pass `show` prints the warnings too",
          "show=False is the default of this function: a call that does not pass `show` prints them too." in d_)
d_ = " ".join((multivariate.vecm_fit.__doc__ or "").split())
check("the docstring of multivariate.vecm_fit says that with rank zero or full its reading is under \"message\" and "
      "is not printed with show=False",
      'With rank zero or full there is no "warnings": the reading is under "message", and show=False prints nothing '
      'of it.' in d_)

# the helper of this file that compares two results
check("the comparison of two results used above tells apart two numpy numbers, two numpy flags, two dates and two "
      "sets that differ, and two lists that differ in one item",
      not same_result({"a": np.int64(1)}, {"a": np.int64(2)}) and not same_result(np.bool_(True), np.bool_(False))
      and not same_result(np.float32(1.5), np.float32(2.5)) and not same_result(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"))
      and not same_result({1, 2}, {1, 3}) and not same_result([1, np.int64(2)], [1, np.int64(3)])
      and same_result({"a": np.int64(1), "b": [np.float64("nan")]}, {"a": np.int64(1), "b": [np.float64("nan")]}))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
