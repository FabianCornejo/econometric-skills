"""v2.12.41: state_space.level_change, the interval for how much the level of a series changed between two dates (NOVO-04 of the backlog); a
NOTICE on the bands of the states of state_space.unobserved_components (SS-04); and the line inference.n_for_power prints when the two groups
differ in size (INF-11). The checks of the function itself are in tests/test_state_space.py (the block "v2.12.41"). Here: what the texts of
the release say about it, each number against a calculation made in this file or against the other places that give it; the example of the
reference run as written; and that nothing else of the package changed.

Run from the repository root:  python3 tests/test_v21241.py
With --print-hashes it prints the constant of the package for the tree it is in (it was taken from the tree of v2.12.40).
"""
import contextlib
import hashlib
import io
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import inference as inf  # noqa: E402
import reporting  # noqa: E402
import state_space as ss  # noqa: E402

warnings.simplefilter("ignore")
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


def read(rel):
    return raw(rel).decode("utf-8")


def version(v):
    return tuple(int(x) for x in v.split("."))


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


REP, INF, SSP = (f"econometrics/scripts/{f}.py" for f in ("reporting", "inference", "state_space"))
IR, SSR, TEACH = (f"econometrics/references/{f}.md" for f in ("interpretation-rules", "state-space-regimes", "teaching"))


# ---------------------------------------------------------------------------------- the package without what this release added
def _cut(text, a, b):
    """`text` without what goes from the first `a` up to, and not including, the first `b` after it; unchanged when `a` is not there."""
    if a not in text:
        return text
    i = text.index(a)
    return text[:i] + text[text.index(b, i):]


def _undo(rel, text):
    """The file as it was in v2.12.40: each addition of v2.12.41 taken out, each changed line put back."""
    if rel == SSP:
        text = _cut(text, "level_change(y, start, end, seasonal, exog)\n", "kalman_steady_state(A, C, G, H, var_lags)  Riccati")
        text = _cut(text, "_BAND_MIN_N = 100 ", "\n\ndef _sv():")
        text = _cut(text, "    The bands of the states (v2.12.41):", "    Autocorrelation of the innovations (v2.12.19):")
        text = _cut(text, "    # v2.12.41 (SS-04):", '    used = {"trend": trend, "ar": ar,')
        text = _cut(text, "# " + "-" * 94 + " level_change (v2.12.41)\n", "def _pbh(A, B, rows: bool) -> bool:")
    elif rel == INF:
        text = _cut(text, '\n    In two_sample with a ratio other than 1, "n" is the size of the first group', '"""\n    e = _one_number(effect) ')
        text = _cut(text, "        size = f\"{out['n']} {unit}\"\n", '        print(f"\\nTo detect a difference of {e:g}')
        text = text.replace('f"{alpha:g}: n = {size} (power', "f\"{alpha:g}: n = {out['n']} {unit} (power")
    elif rel == IR:
        text = text.replace("84 of the functions that take `show`, in 24 modules, return warnings (83 until v2.12.40), in",
                            "83 of the functions that take `show`, in 24 modules, return warnings, in")
    elif rel == SSR:
        text = _cut(text, "| How much the level changed between two dates, with an interval (v2.12.41) | `level_change` |\n",
                    "| A system whose matrices are known")
        text = text.replace("from state_space import unobserved_components, level_change, kalman_steady_state",
                            "from state_space import unobserved_components, kalman_steady_state")
        text = _cut(text, 'lc = level_change(y, "2024-01", "2024-12", seasonal=12)', "ss = kalman_steady_state(A=0.9")
        text = _cut(text, "- **The change of the level between two dates comes from `level_change`",
                    "- **Compare models with a different number of diffuse states")
    elif rel == TEACH:
        text = _cut(text, "| Level and noise of a series (local level, measurement error, missing dates);", "| Stationarity, unit roots | TS |")
    elif rel == REP:
        text = text.replace('SKILL_VERSION = "2.12.41"', 'SKILL_VERSION = "2.12.40"')
    return text


PARTS = ("scripts", "references", "statistics", "modes", "hooks", "agents")
FILES = sorted({p.relative_to(ROOT).as_posix() for d in PARTS for p in (ROOT / "econometrics" / d).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})
CHANGED = (SSP, INF, IR, SSR, TEACH, REP)


def _package():
    """Every file of the package, the six that this release changed with its changes undone: one SHA-256 of all of them."""
    h = hashlib.sha256()
    for f in FILES:
        data = raw(f)
        if f in CHANGED:
            data = _undo(f, data.decode("utf-8")).encode()
        h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest(), len(FILES)


if "--print-hashes" in sys.argv:
    print("PACKAGE", _package())
    sys.exit(0)

PACKAGE = "894382f0086f4a3d20bff0d1f3d9178d192a8d791c624805c80909cb54637a3d"                      # taken from the tree of v2.12.40 with --print-hashes

mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 41)
entry = cl.split("## v2.12.41 — ", 1)[1].split("\n## v2.12.40 — ", 1)[0] if "## v2.12.41 — " in cl else ""
check("version 2.12.41 or later in reporting.py and the marketplace; the v2.12.41 entry of the CHANGELOG exists, before v2.12.40's, with no "
      "placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 41) and version(mkt["version"]) >= (2, 12, 41) and entry != ""
               and "@@" not in entry and cl.index("## v2.12.41 — ") < cl.index("## v2.12.40 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))

src, ssr, teach = read(SSP), read(SSR), read(TEACH)
lc_doc = ss.level_change.__doc__ or ""
uc_doc = ss.unobserved_components.__doc__ or ""


# ---------------------------------------------------------------------------------- 1. what the docstring says of the two standard errors
def _dense(y, q, s, t):
    """The local level with known variances (shock of the level q, error 1), the level of the first date with a flat prior: the posterior
    covariance of the levels of dates s and t given y, by generalized least squares on dense matrices (no filter and no smoother)."""
    n = len(y)
    o = ~np.isnan(y)
    L = np.tril(np.ones((n, n)))
    L[:, 0] = 0.0
    K = q * L @ L.T                                             # covariance of the levels around the first one
    Vi = np.linalg.inv(K[np.ix_(o, o)] + np.eye(o.sum()))
    one = np.ones(o.sum())
    E = np.zeros((n, 2))
    E[s, 0] = E[t, 1] = 1.0
    k = K[:, o].T @ E
    d = E.sum(0) - one @ Vi @ k                                 # what the unknown first level adds
    return E.T @ K @ E - k.T @ Vi @ k + np.outer(d, d) / (one @ Vi @ one)


def _two_errors():
    g = np.random.default_rng(20261231)
    ratio = []
    for i in range(200):
        n = int(g.integers(12, 90))
        q = 10 ** g.uniform(-2, 1)
        y = np.cumsum(g.normal(0, np.sqrt(q), n)) + g.normal(0, 1, n)
        if i % 2:
            y[g.choice(np.arange(1, n - 1), n // 6, replace=False)] = np.nan
        s, t = sorted(g.choice(n, 2, replace=False))
        C = _dense(y, q, s, t)
        ratio.append(np.sqrt(C[0, 0] + C[1, 1]) / np.sqrt(C[0, 0] + C[1, 1] - 2 * C[0, 1]))
    lo, hi = f"{min(ratio):.3f}", f"{max(ratio):.3f}"
    said = re.search(r"that sum gave (\S+) to (\S+) times the right standard error", lc_doc)
    return (said is not None and (lo, hi) == said.groups() and min(ratio) > 1 - 1e-9
            and f"gave {lo} to {hi} times" in entry), (lo, hi, said and said.groups())


check("the docstring of level_change says the sum of the variances of the two smoothed levels gave 1.000 to 3.313 times the right standard "
      "error in 200 simulated designs: the same designs, with the covariance of the two levels by generalized least squares in this file, "
      "give those two numbers, and the CHANGELOG repeats them", _two_errors)


# ---------------------------------------------------------------------------------- 2. the example of the reference, run as written
def _example():
    line = [ln for ln in ssr.splitlines() if ln.startswith("lc = level_change(")]
    imp = [ln for ln in ssr.splitlines() if ln.startswith("from state_space import ") and "level_change" in ln]
    if len(line) != 1 or len(imp) != 1:
        return False, (line, imp)
    g = np.random.default_rng(4141)
    months = pd.period_range("2019-01", "2024-12", freq="M")
    level = 50 + np.cumsum(g.normal(0, 0.5, len(months)))
    y = pd.Series(level + np.tile(g.normal(0, 2, 12), 6) + g.normal(0, 1, len(months)), index=months)
    out = {}
    for idx in (months, months.to_timestamp()):
        ns = {"y": pd.Series(y.to_numpy(), index=idx)}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(imp[0] + "\n" + line[0], ns)                                   # noqa: S102
        out[type(idx).__name__] = ns["lc"]
    a, b = out["PeriodIndex"], out["DatetimeIndex"]
    true = level[-1] - level[-12]
    return (a["used"]["positions"] == [60, 71] and a["used"]["distance"] == 11 and a["used"]["seasonal"] == 12
            and abs(a["estimate"] - b["estimate"]) < 1e-9 and a["ci_low"] < a["estimate"] < a["ci_high"]
            and abs(a["estimate"] - (a["levels"]["end"] - a["levels"]["start"])) < 1e-9
            and a["ci_low"] <= true <= a["ci_high"]), (a["used"]["positions"], a["estimate"], a["ci_low"], a["ci_high"], true)


check("state-space-regimes.md section 1b: the line of level_change and its import, run as written on six years of a monthly series with a "
      "seasonal (a PeriodIndex and a DatetimeIndex), give the change from January to December of 2024 (positions 60 and 71), the same in "
      "both, with an interval around it that holds the change of the simulated level", _example)


# ---------------------------------------------------------------------------------- 3. the same measured numbers in every place
def _same_numbers():
    notice = src.split("# v2.12.41 (SS-04):", 1)[1].split("    used = {", 1)[0]
    notice = " ".join(re.findall(r'"([^"]*)"', notice))                        # the literals of the NOTICE, joined
    rule = [ln for ln in ssr.splitlines() if ln.startswith("- **The bands of the states are too narrow in a short series**")]
    where = {"the NOTICE": notice, "the docstring of unobserved_components": " ".join(uc_doc.split()), "the reference": rule[0] if rule else ""}
    want = {"the NOTICE": ("81% to 93%", "62%", "93% to 96%", "fewer than"),
            "the docstring of unobserved_components": ("81% to 88%", "81% to 93%", "89% to 95%", "94% to 96%", "81% to 93%", "62%", "93% to 96%",
                                                       "fewer than 100 observations"),
            "the reference": ("81% to 88%", "81% to 93%", "89% to 95%", "94% to 96%", "93% to 96%", "fewer than 100 observations")}
    gone = [(k, w) for k, ws in want.items() for w in ws if w not in where[k]]
    lc_doc = " ".join((ss.level_change.__doc__ or "").split())
    block = {"the three NOTICEs of level_change on the index": " ".join(re.findall(r'"([^"]*)"', src.split("    absent = (", 1)[1].split("\n    if spacing", 1)[0])),
             "the docstring of level_change": lc_doc, "the CHANGELOG": entry, "VALIDATION.md": read("VALIDATION.md")}
    scope = {"the three NOTICEs of level_change on the index": "start or end next to the block", "the docstring of level_change": "start or end next to the block",
             "the CHANGELOG": "start or end was next to the block", "VALIDATION.md": "start or end next to the block"}
    gone += [(k, w) for k, t in block.items() for w in ("36% to 86%", scope[k]) if w not in t]
    gone += [(k, "across or next to") for k, t in block.items() if "across or next to" in t]
    return gone == [] and ss._BAND_MIN_N == 100 and src.count("{absent}") == 3, gone


check("the coverage of the bands of unobserved_components is given with the same numbers in its NOTICE, in its docstring and in "
      "state-space-regimes.md (81% to 88% with n = 40, 81% to 93% with 80, 89% to 95% with 200, 94% to 96% with 500; with the NOTICE 81% "
      "to 93%, without it 93% to 96%), and the limit of 100 observations is the constant of the code; the share of level_change with a "
      "block of dates absent (36% to 86%, start or end next to the block) is the same in its three NOTICEs on the index, its docstring, "
      "the CHANGELOG and VALIDATION.md", _same_numbers)


def _texts():
    mark = re.compile("@@[A-Z][A-Z0-9_]*@@")                                    # how a number still to be filled in was written
    bad = [f for f in FILES + ["tests/test_state_space.py", "tests/test_inference.py", "VALIDATION.md", "README.md"] if mark.search(read(f))]
    row = [ln for ln in teach.splitlines() if "`state_space.level_change`" in ln]
    table = [ln for ln in ssr.splitlines() if ln.endswith("| `level_change` |")]
    skill = read("econometrics/SKILL.md")
    return (bad == [] and len(row) == 1 and "`state_space.unobserved_components`" in row[0] and len(table) == 1
            and "level_change(y, start, end, seasonal, exog)" in (ss.__doc__ or "") and "level_change" not in skill
            and "level_change gives an interval" in uc_doc), (bad, len(row), len(table))


check("no placeholder is left in the package, the tests or the diaries; the function is in the list at the top of state_space.py, in the "
      "table and the rules of state-space-regimes.md section 1b, in the curriculum map of teaching.md and in the docstring of "
      "unobserved_components, and SKILL.md does not name it (no routing changed)", _texts)


# ---------------------------------------------------------------------------------- 4. INF-11: the line of n_for_power
def _line():
    def said(**k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r = inf.n_for_power(0.5, **k)
        return r, out.getvalue().strip().split(": n = ")[1]
    r4, s4 = said(ratio=4)
    r1, s1 = said()
    rp, sp = said(design="paired")
    return (s4 == f"{r4['n']} in the first group and {r4['n_total'] - r4['n']} in the second (ratio 4), {r4['n_total']} in all "
                  f"(power {r4['power']:.4g})" and r4["n_total"] == 5 * r4["n"]
            and s1 == f"{r1['n']} per group (power {r1['power']:.4g})" and sp.startswith(f"{rp['n']} pairs (power ")), (s4, s1, sp)


check("n_for_power with ratio 4 prints the size of each group and the total (it printed the first as 'per group'); with equal groups and "
      "with pairs the line is that of v2.12.40", _line)

# ---------------------------------------------------------------------------------- 5. nothing else changed
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.41", lambda: (
        mkt["version"] == "2.12.41" and cl.split("\n## ", 2)[1].startswith("v2.12.41 — ")))

    def _same_package():
        h, n = _package()
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            same = all(z.read(f).replace(b"\r\n", b"\n") == raw(f) for f in CHANGED)
        return (n == 66 and h == PACKAGE and same), (n, h, same)

    check("the package is that of v2.12.40 but for what this release added: the 66 files of the scripts, the references, SKILL.md, the "
          "entry points, the hooks and the agents have the SHA-256 of that release (of all of them) once the version number is undone, "
          "level_change, the NOTICE on the bands, its constant and the two passages of docstring are cut from state_space.py, the new "
          "line and sentence from inference.py, and the new rows, rules and lines from the three references (unobserved_components "
          "computes what it computed); the six files that changed are in the packed skill as they are here", _same_package)
else:
    print("SKIP the files of v2.12.40: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
