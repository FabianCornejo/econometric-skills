"""v2.12.15: numbers that cannot be, without a warning (estimation._table with a variance of zero or less,
regimes.regime_summary, simulation.monte_carlo) and the texts of tables: the release's own checks.

The functions are tested in the files of their modules (T4): tests/test_estimation.py, test_estimation_simulated.py,
test_regimes.py, test_simulation.py (new), test_reporting.py and test_diagnostics.py. This file holds what belongs to
the release: the version, the CHANGELOG entry with each measured number once (the measurements are in
claude/scripts/v21215 of the development repository), the cuts and the sentences that carry measured numbers in
docstrings, rules and references, the VALIDATION.md row, and, while 2.12.15 is the current version, that every other
file of econometrics/ equals v2.12.14's (SKILL.md included: no routing round).

Run from the repository root:  python3 tests/test_v21215.py
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import diagnostics  # noqa: E402
import discrete_choice  # noqa: E402
import estimation  # noqa: E402
import regimes  # noqa: E402
import reporting  # noqa: E402
import simulation  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def once(text, words):
    return [w for w in words if text.count(w) != 1]


def flat(f):
    return " ".join((f.__doc__ or "").split())


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.15 — ", 1)[1].split("\n## v2.12.14 — ", 1)[0] if "## v2.12.15 — " in cl else ""
check("version 2.12.15 or later in reporting.py and the marketplace; the v2.12.15 entry of the CHANGELOG exists, before "
      "v2.12.14's", tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 15)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 15) and entry != ""
      and cl.index("## v2.12.15 — ") < cl.index("## v2.12.14 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("was zero or negative in 801", "se 9.2e-12, z 1.1e11, p = 0", "1e-9 or less of the terms that cancel",
       "98% of those cases fall below that cut", "from a correlation of 1 - 2e-9 on", "in 228 exact fits",
       "exactly 0 in 176", "|t| from 9e14 to 5e17", "2 machine epsilons or less", "stayed under 0.70 eps",
       "2.2 to 5.6 eps", "within 9% of the right ones", "up to 37% off", "2,975 and 2,989 of 3,000 price paths",
       "1e-8 of |mean| or less per period", "at most 1.8e-9 in 6,000 paths", "leaves 5e-8 and keeps its number",
       "`mean_mcse`, `n_valid`, `coverage_mcse`, `n_ci`", "a coverage of 0.922", "covers 93.8% by this measure",
       "0.53 to 0.56 with one feature", "0.31 to 0.35 with two", "0.22 to 0.25 with three", "0.13 to 0.15 with five",
       "0.07 to 0.09 with ten", "ARI = 1.0 on zero pairs", "94% to 95% with 4 decimals and 45% to 50% with 2",
       "0.1% of regimes of 5 rows at most", "rows may miss 1 by up to 1e-5", "no S1, 6 S2, 7 S3", "no S1, 3 S2, 9 S3",
       "an annual Sharpe of 10 is flagged in 1.5% of regimes of 5 rows", "a median of 10 to 13, and up to 159", '"probabilities" of 5 and -4', "121 characters with three "
       "columns and 155 with long titles", "158 characters wide instead of 51", "0.14877, where HC1 by hand is 0.14952",
       "(`treatments`, `questions`, `estimands`, `designs`, `datasets`, `horizons`)",
       "A replicated against a fixed reference: 152; B known truth: 148; C execution only: 9; D no test: 6")
check("the CHANGELOG entry gives the measured numbers, each once (the variance rule and its two cuts, the regimes, "
      "the Monte Carlo columns, the silhouette, the tables, the levels)", once(entry, _cw) == [], once(entry, _cw))
check("the cuts are the measured ones: DELTA_CANCEL 1e-9, NLS_EXACT_EPS 2, FLAT_VOL 1e-8; from review r1, "
      "NEAR_FLAT_VOL 0.1 with NEAR_FLAT_MIN 5 and P_ROW_TOL 1e-5 (r2)",
      (estimation.DELTA_CANCEL, estimation.NLS_EXACT_EPS, regimes.FLAT_VOL) == (1e-9, 2.0, 1e-8)
      and (getattr(regimes, "NEAR_FLAT_VOL", None), getattr(regimes, "NEAR_FLAT_MIN", None),
           getattr(regimes, "P_ROW_TOL", None)) == (0.1, 5, 1e-5),
      (estimation.DELTA_CANCEL, estimation.NLS_EXACT_EPS, regimes.FLAT_VOL))
dd, nd = flat(estimation.delta_method), flat(estimation.nls)
_dw = ('attrs["warnings"] is a list of dicts with keys ["level", "message", "action"] (v2.12.15)',
       "has no standard error: se, the statistic, p and the interval are NaN", "1e-9 or less of the terms that cancel",
       "98% of such cases fall below the cut", "(1 - rho)/(1 + rho)", "1 - 2e-9 (measured: none flagged at 1 - 1e-8)")
_nw = ("sqrt(SSR / sum y^2) of 2 machine epsilons or less", "se = 0 or 1e-17, |t| of 1e15 and p = 0",
       "measured within 9% of the right ones", "one of 3e-16 is below the cut", "is refused with a ValueError that says so")
check("delta_method's and nls's docstrings carry their rule and its measured numbers, each once; delta_method has show",
      once(dd, _dw) == [] and once(nd, _nw) == []
      and inspect.signature(estimation.delta_method).parameters["show"].default is True, (once(dd, _dw), once(nd, _nw)))
rd, md = flat(regimes.regime_summary), flat(simulation.monte_carlo)
_rw = ("Returns a DataFrame (v2.12.15: columns exact)", '"share_time"', '"ann_mean"', '"ann_vol"', '"sharpe" ann_mean / ann_vol',
       '"avg_duration"', "above 1e4 in 99% of 6,000 cases", "SD of 1e-8 of |mean| or less per period",
       "at most 1.8e-9", "prices published with 8 decimals or fewer", "A notice, numbers kept: SD of a tenth of |mean| or less",
       "94% to 95% with 4 decimals and 45% to 50% with 2 decimals", "0.1% of regimes of 5 rows at most",
       "does NOT reliably catch", "a median of 10 to 13, and up to 159", "Daily returns with a true annual Sharpe",
       "an annual Sharpe of 10 is flagged in 1.5% of regimes of 5 rows, one of 20 in 15%")
_mw = ("Returns a DataFrame (v2.12.15: columns exact)", '"mean_mcse"', '"n_valid"', '"coverage_mcse" Monte Carlo standard error of "coverage"', '"n_ci" replications',
       "sqrt(c (1 - c) / n_ci)", "between 92% and 98%", "at least one estimator that returns (estimate, se)", "covers 93.8% by this measure, P(|t24| <= 1.96)",
       'attrs["used"] dict with keys ["R", "seed", "alpha", "critical_value", "truth"]')
check("regime_summary's and monte_carlo's docstrings: the Returns block with every column and the measured numbers, "
      "each once; both have show=True", once(rd, _rw) == [] and once(md, _mw) == []
      and inspect.signature(regimes.regime_summary).parameters["show"].default is True
      and inspect.signature(simulation.monte_carlo).parameters["show"].default is True, (once(rd, _rw), once(md, _mw)))
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.15\n", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.15\n" in ir else ""
_iw = ('**NaN standard errors are reported as "not available", with the reason.**', "Never write p = 0",
       "**A variance that survives a cancellation is quoted with its warning.**", "centre or rescale the regressors",
       "**A regime without variation has no Sharpe ratio.**", "above 1e4 in 2,975 of 3,000 such regimes",
       "**A simulated coverage comes with its Monte Carlo error and its failures.**", "usually seen between 92% and 98%",
       "shows 93.8%", '**The silhouette of K-means has no "strong" line.**', "0.53 to 0.56 with one feature",
       "0.13 to 0.15 with five", "never compare with 0.5", "Those values are a reference", "a notice flags an SD of a tenth of the mean or less")
check("interpretation-rules.md has the section of v2.12.15 with its five rules and their numbers, each once",
      once(sec, _iw) == [] and ir.count("## Rules added in v2.12.15\n") == 1
      and ir.index("## Rules added in v2.12.15\n") < ir.index("## Rules added in v2.12.14\n"), once(sec, _iw))
sr, tm = read("econometrics/references/state-space-regimes.md"), read("econometrics/references/teaching.md")
check("state-space-regimes.md no longer gives the silhouette cut-off and says what a regime without variation gets; "
      "teaching.md says to quote a simulated coverage with its Monte Carlo error",
      "> 0.5 strong" not in sr and sr.count("0.53 to 0.56 with one feature, 0.31 to 0.35 with two and 0.13 to 0.15 with five") == 1
      and sr.count("has Sharpe NaN with a warning") == 1 and tm.count("`coverage_mcse`") == 1
      and tm.count("quote a simulated coverage with that error") == 1)
src = {m.__name__: Path(m.__file__).read_text(encoding="utf-8") for m in (regimes, diagnostics, discrete_choice, reporting)}
check("the old texts are gone from the code: the silhouette verdict, the added 'Adj. R²' row, 'HC1 = QML-robust', the "
      "one-row note 'Standard errors in parentheses. '",
      "weak structure)" not in src["regimes"].replace('said > 0.5 strong, < 0.25\n    weak)', "")
      and '"Adj. R²": lambda' not in src["diagnostics"] and "(HC1 = QML-robust);" not in src["discrete_choice"]
      and '"Standard errors in parentheses. "' not in src["reporting"]
      and "the default \"HC1\" is HC0, without the n/(n - k) factor" in flat(discrete_choice.binary_effects)
      and '"R-squared Adj."' in flat(diagnostics.comparison_table))
# review r1 (mutant c01): the sentence of binary_effects's docstring, computed. The HC0 sandwich of a Logit by hand:
# (X'WX)^-1 X' diag((y - p)^2) X (X'WX)^-1 with W = p (1 - p); HC1 would multiply it by n / (n - k).
import numpy as np  # noqa: E402
import statsmodels.api as sm  # noqa: E402
_g = np.random.default_rng(5)
_X = sm.add_constant(_g.normal(size=(150, 2)))
_y = (_g.random(150) < 1 / (1 + np.exp(-(_X @ [0.2, 0.8, -0.5])))).astype(float)
_fits = {c: sm.Logit(_y, _X).fit(disp=0, cov_type=c) for c in ("HC0", "HC1", "HC3")}
_p = _fits["HC0"].predict(_X)
_Hi = np.linalg.inv((_X * (_p * (1 - _p))[:, None]).T @ _X)
_se0 = np.sqrt(np.diag(_Hi @ ((_X * ((_y - _p) ** 2)[:, None]).T @ _X) @ _Hi))
check("binary_effects's docstring, computed: statsmodels gives the same standard errors for a Logit asked HC0, HC1 or "
      "HC3, equal to the HC0 sandwich written by hand (1e-6) and 1% below HC1 by hand at n 150, k 3",
      all(np.allclose(_fits[c].bse, _se0, rtol=1e-6) for c in _fits)
      and not np.allclose(_fits["HC1"].bse, _se0 * np.sqrt(150 / 147), rtol=5e-3),
      {c: np.asarray(f.bse).round(6).tolist() for c, f in _fits.items()})
va = read("VALIDATION.md")
rows = [[c.strip() for c in ln.split("|")[1:-1]] for ln in va.split("\n") if ln.startswith("| `simulation.monte_carlo`")]
check("VALIDATION.md: monte_carlo is level A against closed forms written in test_simulation.py; this release's "
      "entry (and the summary, while it is the current version) counts 152 A, 148 B, 9 C and 6 D", len(rows) == 1 and rows[0][1] == "A" and len(rows[0]) == 7
      and "test_simulation.py" in rows[0][5] and "v2.12.15 (D → A)" in rows[0][6] and "0.9383" in rows[0][2]
      and (reporting.SKILL_VERSION != "2.12.15" or "level A 152, level B 148, level C 9, level D 6" in va)
      and "A replicated against a fixed reference: 152; B known truth: 148" in entry, rows)
pend = read("tests/returns_block_pending.txt").split()
check("regime_summary and monte_carlo left the list of functions without a Returns block",
      "regimes.regime_summary" not in pend and "simulation.monte_carlo" not in pend)

# every file of econometrics/ but the nine changed equals v2.12.14's (f0fcb9a; hashed from git there, LF)
CHANGED = {"econometrics/scripts/" + f for f in ("estimation.py", "regimes.py", "simulation.py", "reporting.py",
                                                 "diagnostics.py", "discrete_choice.py")} | {
    "econometrics/references/" + f for f in ("interpretation-rules.md", "state-space-regimes.md", "teaching.md")}
if reporting.SKILL_VERSION == "2.12.15":
    import subprocess  # noqa: E402
    try:
        ls = subprocess.run(["git", "ls-files", "econometrics"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        files = [f for f in ls.stdout.split("\n") if f] if ls.returncode == 0 and ls.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        files = None
    if files is None:
        files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and "results" not in p.parts]
    files = sorted(f for f in files if f not in CHANGED)
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).digest())
    check("every file of econometrics/ but the six scripts and three references changed (168) equals v2.12.14's "
          "(SKILL.md included: no routing round)",
          len(files) == int("168") and h.hexdigest() == "89f4ee1289cf531cb215d8150984343cb89e4b83942cf03a5adea90a12bcd8f1", (len(files), h.hexdigest()))
else:
    print("SKIP the econometrics/ tree check: it holds only while 2.12.15 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
