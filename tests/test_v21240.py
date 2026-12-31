"""v2.12.40: the last line of reporting.deliverable_check asks for the form of the answer to a test that does not reject (each one in its own
table row or sentence, with its own interval and its own detectable effect), and inference.power_curve and inference.n_for_power refuse the
arguments that gave a number that means nothing (INF-05 of the backlog). Here: the line, word for word and against the line of v2.12.39;
the arm injected of the measure, which is that line of v2.12.39; the refusals, one for each argument; that every value the functions
accepted in v2.12.39 gives the same result (a grid whose results were taken from that release); and that nothing else of the package
changed.

Run from the repository root:  python3 tests/test_v21240.py
With --print-hashes it prints the constants of the grids and of the package for the tree it is in (they were taken from the tree of v2.12.39).
"""
import contextlib
import decimal
import hashlib
import io
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401
import inference as inf  # noqa: E402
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


REP, INF = "econometrics/scripts/reporting.py", "econometrics/scripts/inference.py"
# the clause of the last line of deliverable_check about the tests that do not reject, before (v2.12.39) and now (v2.12.40)
OLD_CLAUSE = "for each test that does not reject give the interval and the effect it could have detected"
NEW_CLAUSE = ("each test that does not reject goes in its own table row or sentence, with its own interval and its own detectable "
              "effect")
LINE_V21239 = ("  Before you write the answer, which this check does not read: round each number from its full value, not from a printed "
               "rounding; beside a clustered standard error say the level and the number of clusters; " + OLD_CLAUSE + "; say which results "
               "came from code written for this session, not from a function of the skill")
LINE_V21240 = LINE_V21239.replace(OLD_CLAUSE, NEW_CLAUSE)
# the three lines of reporting.py that hold the clause (the string of the print is cut where the source cuts it), before and now
BLOCK_V21239 = ('             "a printed rounding; beside a clustered standard error say the level and the number of clusters; for each test "\n'
                '             "that does not reject give the interval and the effect it could have detected; say which results came from "\n'
                '             "code written for this session, not from a function of the skill")')
BLOCK_V21240 = ('             "a printed rounding; beside a clustered standard error say the level and the number of clusters; each test "\n'
                '             "that does not reject goes in its own table row or sentence, with its own interval and its own detectable "\n'
                '             "effect; say which results came from code written for this session, not from a function of the skill")')


# ---------------------------------------------------------------------------------- grids: what the two functions gave in v2.12.39
# The power of the grids is rounded to 5 places before it is hashed: the minimum dependencies (scipy 1.14.1) give the same cells to within 3.3e-11,
# and no cell of the grids lies within 6e-9 of a rounding boundary at 5 places, 190 times that difference (at 9 places the minimum job of the CI
# of PR #120 differed in one cell). The margin is computed in claude/scripts/v21240/testes/margem_arredondamento.py of the development notes.
PLACES = 5


def _n_grid():
    """n_for_power at every value of a grid of arguments the function accepted in v2.12.39: n, n_total and the power at n, to 5 decimals (see PLACES)."""
    rows = []
    for design, alt, test, e, pw, a, ratio in itertools.product(
            ("two_sample", "one_sample", "paired"), ("two-sided", "less", "greater"), ("t", "z"), (0.2, 0.7, -1.0, 3.0), (0.8, 0.873, 0.95),
            (0.05, 0.01, 0.037), (1.0, 2.0, 0.5)):
        if design != "two_sample" and ratio != 1.0:
            continue
        if (alt == "less" and e > 0) or (alt == "greater" and e < 0):     # the test of the other side never reaches the power
            continue
        r = inf.n_for_power(e, sd=1.5, power=pw, design=design, alternative=alt, alpha=a, ratio=ratio, test=test, show=False)
        rows.append((design, alt, test, e, pw, a, ratio, r["n"], r["n_total"], round(r["power"], PLACES)))
    return rows


def _curve_grid():
    rows = []
    for design, alt, test, sd, a, ratio in itertools.product(("two_sample", "one_sample", "paired"), ("two-sided", "less", "greater"),
                                                              ("t", "z"), (1.0, 2.5), (0.05, 0.01, 0.037), (1.0, 1.5)):
        if design != "two_sample" and ratio != 1.0:
            continue
        c = inf.power_curve([0.1, 0.5, 1.0, -0.4], [3, 10, 50, 300], sd=sd, test=test, design=design, alternative=alt, alpha=a, ratio=ratio,
                            show=False)
        rows.append([round(float(v), PLACES) for v in c["power"]])
    return rows


def _wide_grid():
    """Both functions far from the values of the two grids above: sd of 0.01 and 300, ratio of 0.2 and 25, a target power of 0.3, 0.55 and 0.99,
    alpha of 0.4. n_for_power's n and n_total, its power and power_curve's at n = 7 and 40, to 5 decimals (see PLACES)."""
    rows = []
    for design, test, d, sd, pw, ratio, a in itertools.product(("two_sample", "one_sample"), ("t", "z"), (0.12, -0.31), (0.01, 300.0),
                                                                (0.3, 0.55, 0.99), (0.2, 25.0), (0.05, 0.4)):
        if design != "two_sample" and ratio != 25.0:
            continue
        if pw < a:                # any n reaches a target below alpha: with ratio 0.2 v2.12.39 gave n = 2, 0.4 observation in the second group
            continue
        r = inf.n_for_power(d * sd, sd=sd, power=pw, design=design, alpha=a, ratio=ratio, test=test, show=False)
        c = inf.power_curve(d * sd, [7, 40], sd=sd, test=test, design=design, alpha=a, ratio=ratio, show=False)["power"]
        rows.append((design, test, d, sd, pw, ratio, a, r["n"], r["n_total"], *(round(float(v), PLACES) for v in (r["power"], r["d"], *c))))
    return rows


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


PARTS = ("scripts", "references", "statistics", "modes", "hooks", "agents")
FILES = sorted({p.relative_to(ROOT).as_posix() for d in PARTS for p in (ROOT / "econometrics" / d).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})


def _inference_outside():
    """inference.py without what lies between the line of the constant before power_curve (or the def, in v2.12.39) and the integral that comes
    after n_for_power: the rest of the file, as one text."""
    text = raw(INF).decode("utf-8")
    start = text.index("_N_LIMIT = 2 ** 53") if "_N_LIMIT = 2 ** 53" in text else text.index("def power_curve(")
    end = text.index("\n_DET_X, _DET_W = ")
    return text[:start] + "\n@@\n" + text[end:]


def _package():
    """Every file of the package, the version number and the clause of reporting.py undone, and inference.py without the part of the two
    functions: one SHA-256 of all of them."""
    h = hashlib.sha256()
    for f in FILES:
        data = raw(f)
        if f == REP:
            data = data.replace(BLOCK_V21240.encode(), BLOCK_V21239.encode()).replace(b'SKILL_VERSION = "2.12.40"', b'SKILL_VERSION = "2.12.39"')
        if f == INF:
            data = _inference_outside().encode()
        h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest(), len(FILES)


if "--print-hashes" in sys.argv:
    print("N_GRID", _digest(_n_grid()))
    print("CURVE_GRID", _digest(_curve_grid()))
    print("WIDE_GRID", _digest(_wide_grid()), len(_wide_grid()))
    print("PACKAGE", _package())
    sys.exit(0)

# what v2.12.39 gave, taken from the tree of that release with --print-hashes
N_GRID = "59053368f918256be6fbb1abea1be815f6dccac4cbf817b304524e6bda9ece59"
CURVE_GRID = "0a03ea46f9cc2dfaee104a5c3ba160461883aa856ffba1802386f30270d4170d"
WIDE_GRID = "864b3920897da881946d00f29aacb7c9da3995b05ea640b69bb27ded4124570c"
PACKAGE = "17d4329316b5e3b2529be85ca8ce375465cc19bd8f6d3d30c78dae87d078f3b9"

mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 40)
entry = cl.split("## v2.12.40 — ", 1)[1].split("\n## v2.12.39 — ", 1)[0] if "## v2.12.40 — " in cl else ""
check("version 2.12.40 or later in reporting.py and the marketplace; the v2.12.40 entry of the CHANGELOG exists, before v2.12.39's, with no "
      "placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 40) and version(mkt["version"]) >= (2, 12, 40) and entry != ""
               and "@@" not in entry and cl.index("## v2.12.40 — ") < cl.index("## v2.12.39 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))


# ---------------------------------------------------------------------------------- 1. the last line of deliverable_check
def _printed(folder):
    """What deliverable_check of a script that passes prints with show=True and with show=False, in a new process, with the scripts of `folder`."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import reporting as r\n"
            "r.deliverable_check('good.py')\nprint('=====')\nr.deliverable_check('good.py', show=False)\n")
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "good.py").write_text("import reporting\nreporting.run_manifest(simulated=True)\n", encoding="utf-8")
        p = subprocess.run([sys.executable, "-c", code, str(folder)], cwd=t, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
        return p.returncode, p.stdout


def _line():
    rc, out = _printed(ROOT / "econometrics" / "scripts")
    shown, silent = out.split("=====\n")
    last = shown.rstrip("\n").split("\n")[-1]
    return (rc == 0 and last == LINE_V21240 and shown.count("Before you write the answer") == 1 and "Before you write" not in silent
            and LINE_V21239 != LINE_V21240 and last.replace(NEW_CLAUSE, OLD_CLAUSE) == LINE_V21239), (rc, last)


check("the last line of deliverable_check with show=True is the sentence of v2.12.40, word for word, once, and never with show=False; the "
      "other three clauses are those of v2.12.39 (the sentence with the old clause back in is the whole line of v2.12.39)", _line)


def _injected(crlf):
    """reporting.py of the copy that the arm injected of L1 and L2 gives a session, from the plugin's folder as it is or checked out with CRLF."""
    cases = ue.load_cases()
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "src"
        src.mkdir()
        (src / "scripts").mkdir()
        text = raw(REP)
        (src / "scripts" / "reporting.py").write_bytes(text.replace(b"\n", b"\r\n") if crlf else text)
        outs = []
        for c in ("L1", "L2"):
            ue.write_injected_copy(src, Path(t) / f"dst{c}", cases[c]["inject"])
            outs.append((Path(t) / f"dst{c}" / "scripts" / "reporting.py").read_bytes())
        return outs, text


def _arm():
    (a1, a2), now = _injected(False)
    (b1, b2), _ = _injected(True)
    want = now.replace(BLOCK_V21240.encode(), BLOCK_V21239.encode())
    return (now.count(BLOCK_V21240.encode()) == 1 and a1 == a2 == want and b1 == b2 == want.replace(b"\n", b"\r\n") and want != now
            and len(now) - len(want) == len(BLOCK_V21240) - len(BLOCK_V21239)), (len(now), len(want))


if CURRENT:               # a later release measures another text with L1 and L2, and changes the arm
    check("the arm injected of L1 and L2 (usage_cases.json) puts the clause of v2.12.39 in the line of reporting.py and changes nothing else, "
          "from a file in LF or in CRLF; both cases take the same text, and the two arms are the package and that copy",
          _arm)


def _cases():
    cases = ue.load_cases()
    text = raw(REP).decode("utf-8")
    return all(cases[c]["inject"]["file"] == "scripts/reporting.py" and ue.case_arms(cases[c]) == ["skill", "injected"]
               and text.count(cases[c]["inject"]["old"]) == 1 and cases[c]["inject"]["old"] == BLOCK_V21240.lstrip()
               and cases[c]["inject"]["new"] == BLOCK_V21239.lstrip() for c in ("L1", "L2")), [ue.case_arms(ue.load_cases()[c]) for c in ("L1", "L2")]


if CURRENT:
    check("L1 and L2 run in the arms skill and injected; the text the injection replaces is the three lines of reporting.py with the clause of "
          "v2.12.40, exactly once there, and the text it puts in is the same three lines with the clause of v2.12.39", _cases)


def _copy_prints():
    (a1, _), _now = _injected(False)
    with tempfile.TemporaryDirectory() as t:
        other = Path(t) / "scripts"
        shutil.copytree(ROOT / "econometrics" / "scripts", other, ignore=shutil.ignore_patterns("__pycache__"))
        (other / "reporting.py").write_bytes(a1)
        rc1, with_new = _printed(ROOT / "econometrics" / "scripts")
        rc2, with_old = _printed(other)
    lines_new, lines_old = with_new.splitlines(), with_old.splitlines()
    differ = [i for i, (x, y) in enumerate(zip(lines_new, lines_old)) if x != y]
    return (rc1 == rc2 == 0 and len(lines_new) == len(lines_old) and len(differ) == 1 and lines_old[differ[0]] == LINE_V21239
            and lines_new[differ[0]] == LINE_V21240), (rc1, rc2, differ)


if CURRENT:
    check("run, the copy of the other arm prints what the package prints but for one line, the last of the call with show=True: in the copy it is "
          "the line of v2.12.39, in the package that of v2.12.40", _copy_prints)


# ---------------------------------------------------------------------------------- 2. INF-05: what power_curve and n_for_power refuse
def _refused(fn, expect, **k):
    try:
        fn(show=False, **k)
    except ValueError as e:
        return expect in str(e) and str(e).startswith(fn.__name__ + ":") if expect else True
    except Exception:  # noqa: BLE001
        return False
    return False


MASKED, TIME = np.ma.array(0.5, mask=True), np.timedelta64(1, "D")       # a value under a mask, and a time difference


def _msg(fn, **k):
    try:
        fn(show=False, **k)
    except Exception as e:  # noqa: BLE001
        return str(e)
    return ""


def _curve_refusals():
    pc = inf.power_curve
    bad = []
    for sd in (0, -1, math.nan, math.inf, "1", None, True, MASKED, TIME):
        if not _refused(pc, "sd must be a positive finite number", effect=0.5, n=10, sd=sd):
            bad.append(("sd", sd))
    for a in (0, 1, 1.5, -0.1, math.nan, 1e-17, "0.05", None, MASKED, TIME):
        if not _refused(pc, "alpha must be strictly between 0 and 1", effect=0.5, n=10, alpha=a):
            bad.append(("alpha", a))
    for r in (0, -1, math.nan, math.inf, "1", None, MASKED, TIME):
        if not _refused(pc, "ratio (the size of the second group over the first) must be a positive finite number", effect=0.5, n=10, ratio=r):
            bad.append(("ratio", r))
    kept = [float(pc(0.5, 10, design=d, ratio=r, show=False)["power"].iloc[0]) for d in ("one_sample", "paired") for r in (0, -1, "x", None)]
    names = [_msg(pc, effect=0.5, n=2, ratio=0.01, test="foo"), _msg(pc, effect=0.5, n=2, ratio=0.01, design="foo")]      # not a NaN
    return (not bad and len(set(kept)) == 1 and 0.2 < kept[0] < 0.4
            and names == ["test must be 't' or 'z'", "design must be 'one_sample', 'paired' or 'two_sample'"]), (bad, kept, names)


check("power_curve refuses an sd that is not a positive finite number (0 gave a power of 1, -1 that of 1), an alpha outside (0, 1) (1.5 gave "
      "a power of 1, 0 a power of 0) and, in two_sample, a ratio that is not (0 gave the power of alpha), each with a ValueError that "
      "names the function and the argument, a masked value and a time difference among them; in one sample and in pairs the ratio is not read and "
      "gives the same power whatever it is; a test or a design it does not know is refused also where the row would be a NaN", _curve_refusals)


def _n_refusals():
    nf = inf.n_for_power
    bad = []
    for e in (math.nan, math.inf, -math.inf, np.ma.masked, None, "1", True):
        if not _refused(nf, "effect must be a finite number", effect=e):
            bad.append(("effect", e))
    for p in (math.nan, 0, 1, -1, 1.5, math.inf, None, "0.8", True, MASKED, TIME):
        if not _refused(nf, "power must be strictly between 0 and 1", effect=0.5, power=p):
            bad.append(("power", p))
    for sd in (0, -1, math.nan, math.inf, "1", None, MASKED, TIME):
        if not _refused(nf, "sd must be a positive finite number", effect=0.5, sd=sd):
            bad.append(("sd", sd))
    for a in (0, 1, 1.5, math.nan, 1e-17, None, MASKED, TIME):
        if not _refused(nf, "alpha must be strictly between 0 and 1", effect=0.5, alpha=a):
            bad.append(("alpha", a))
    for r in (0, -1, math.nan, math.inf, None, MASKED, TIME):
        if not _refused(nf, "ratio (the size of the second group over the first) must be a positive finite number", effect=0.5, ratio=r):
            bad.append(("ratio", r))
    zero = _refused(nf, "", effect=0) and "effect must be non-zero" in _msg(nf, effect=0)
    ok_args = [nf(0.5, power=0.8, show=False)["n"], nf(0.5, power=np.float64(0.8), sd=np.float32(1.0), show=False)["n"]]
    D = decimal.Decimal
    ok_args.append(nf(0.5, sd=D(1), alpha=D("0.05"), ratio=D(1), power=D("0.8"), show=False)["n"])
    dec = nf(D("0.5"), show=False)                                                                 # a TypeError in v2.12.39
    ok_args += [dec["n"], nf(np.array(0.5), show=False)["n"], nf(0.5e5, sd=1e5, show=False)["n"]]    # a 0-d array; an sd of 100000
    low = nf(0.5, power=0.1, show=False)["n"]
    unread = {nf(0.5, design="one_sample", ratio=r, show=False)["n"] for r in (1, 0, "x", None, MASKED)}        # no second group: not read
    return (not bad and zero and ok_args == [64] * 6 and unread == {34} and dec["effect"] == D("0.5") and dec["d"] == 0.5
            and low == 5), (bad, zero, ok_args, unread, dec, low)


check("n_for_power refuses an effect that is not a finite number (NaN gave n = 3 with a power of NaN, infinity n = 2), a power outside (0, 1) "
      "(NaN gave n = 3, 1 gave n = 798 with a power of 1, 0 and -1 n = 2), and an sd, alpha and ratio as power_curve does (sd = 0 gave a "
      "ZeroDivisionError), each with a ValueError that names the function and the argument; an effect of 0 is refused as before; numpy "
      "scalars and Decimal are accepted and give the n of the Python ones (64 a group for 0.5 SD); in one sample the ratio is not read", _n_refusals)


def _small_groups():
    """A group of fewer than one observation is no design. The power for a group of 1 observation by statsmodels' own function."""
    from statsmodels.stats.power import TTestIndPower
    pc = inf.power_curve
    cell = pc([0.5, 1.0], [2, 99, 100, 101], ratio=0.01, show=False)
    got = {(int(r.n), r.effect): r.power for r in cell.itertuples()}
    nan_cells = all(math.isnan(got[(n, e)]) for n in (2, 99) for e in (0.5, 1.0))          # 0.02 and 0.99 observation
    sm = TTestIndPower()
    at100 = [sm.power(effect_size=e, nobs1=100, alpha=0.05, ratio=0.01) for e in (0.5, 1.0)]        # 1.0 observation in the second group
    close = all(abs(got[(100, e)] - s) < 1e-6 for e, s in zip((0.5, 1.0), at100))
    n_big = inf.n_for_power(50, ratio=0.01, show=False)
    n_mid = inf.n_for_power(30, ratio=0.4, show=False)
    n_half = inf.n_for_power(30, ratio=0.5, show=False)
    far = inf.n_for_power(0.5, ratio=0.01, show=False)
    refused = _msg(inf.n_for_power, effect=50, ratio=0.01, max_n=50)
    # 49 * (1/49) is 0.9999999999999999 and 1 / (1/49) is 49.00000000000001 in floating point: the second group has 1 observation at n = 49
    tiny, third = inf.n_for_power(30, ratio=1 / 49, show=False), inf.n_for_power(30, ratio=1 / 3, show=False)
    edge = [float(inf.power_curve(30, n, ratio=r, show=False)["power"].iloc[0]) for n, r in ((49, 1 / 49), (98, 1 / 98), (3, 1 / 3))]
    return (nan_cells and not any(math.isnan(v) for v in edge) and (tiny["n"], tiny["n_total"]) == (49, 50)
            and (third["n"], third["n_total"]) == (3, 4) and close and (n_big["n"], n_big["n_total"]) == (100, 101) and n_big["power"] > 0.99
            and (n_mid["n"], n_mid["n_total"]) == (3, 3 + math.ceil(0.4 * 3)) and (n_half["n"], n_half["n_total"]) == (2, 3)
            and far["n"] == 3173 and far["n_total"] == 3173 + 32
            and refused == "no n up to max_n = 50 gives the second group an observation with ratio = 0.01"), (
        got, at100, n_big, n_mid, n_half, far["n"], refused)


check("with ratio 0.01 the second group has 0.02 observation at n = 2 and 0.99 at n = 99: power_curve gives NaN there, and a number at n = 100 "
      "that is statsmodels' power for a second group of 1; n_for_power starts at the first n with an observation in that group (100 for an "
      "effect of 50 SD, where v2.12.39 gave n = 4 with 0.04; 3 for ratio 0.4, 2 for ratio 0.5, as the ceiling of 1 / ratio says), refuses a "
      "max_n below it; a group of exactly 1 observation, with the product in floating point a hair below 1 (49 x 1/49, 98 x 1/98), "
      "is a design; and for 0.5 SD, where n is far above, it gives the 3173 of v2.12.39", _small_groups)


def _one_rule():
    """The first n of the search is the first n that power_curve takes, at any ratio: below 1 by more than 1e-9 is a NaN and the search starts later."""
    pc, nf = inf.power_curve, inf.n_for_power
    bad = []
    for r in (0.0996, 0.0999, 0.4, 1 / 3, 1 / 49, 0.07, 1 / 8388609, 1 / 835359932923, 3.3e-13,
              float.fromhex("0x1.99999992ba61ap-3")):          # the last: the ceiling of the division is one n short of the rule
        n = nf(1e9, ratio=r, max_n=math.inf, show=False)["n"]                    # an effect that any design with an observation detects
        at = [math.isnan(pc(1e9, m, ratio=r, show=False)["power"].iloc[0]) for m in (n - 1, n)]
        if at != [n - 1 >= 1, False]:
            bad.append((r, n, at))
    # 0.996, 0.999 and 1 - 1e-7 of an observation at n = 10 are not one; 1 - 1e-10 is (the tolerance is 1e-9), and so is exactly 1
    starts = [nf(50, ratio=r, show=False)["n"] for r in (0.0996, 0.0999, (1 - 1e-7) / 10, (1 - 1e-10) / 10, 0.1)]
    starts += [nf(50, ratio=0.01, max_n=100, show=False)["n"]]                                     # the start is the last n allowed
    one = pc(0.5, 1, design="one_sample", test="z", show=False)["power"].iloc[0]                   # one observation, z: a power
    row = pc(2.0, 10, sd=4.0, ratio=0.0996, show=False).iloc[0]                                    # a NaN row: its other cells are its own
    first = [pc(0.5, n, design=g, ratio=q, test=t, show=False)["power"].iloc[0] for n, g, q, t in (
        (0.02, "two_sample", 400, "t"), (0.02, "one_sample", 1, "z"), (0.99, "paired", 1, "z"))]    # the first group, or the only one
    never = [_msg(nf, effect=0.5, ratio=1e-17, max_n=math.inf), _msg(nf, effect=0.5, ratio=1e-320)]
    return (not bad and starts == [11, 11, 11, 10, 10, 100] and 0 < one < 1 and row["d"] == 0.5 and row["n"] == 10 and row["effect"] == 2.0 and math.isnan(row["beta"])
            and math.isnan(row["power"]) and all(math.isnan(v) for v in first)
            and never == ["no n up to 9007199254740992, where the search stops (max_n = inf) gives the second group an observation with ratio = 1e-17",
                          "no n up to max_n = 1000000 gives the second group an observation with ratio = 9.99989e-321"]), (bad, starts, one, dict(row), first, never)


check("one rule for a group with an observation: n_for_power starts at the first n that power_curve takes, for ratios from 0.4 down to 3e-13 "
      "(0.996 and 0.999 of an observation are not one); the first group, one sample and pairs are held to it too; the row of a NaN has the n, "
      "the effect and the d of its own arguments; a ratio no n can serve is refused by name (it was an OverflowError or a false sentence)", _one_rule)


def _target():
    """The printed target is not 100% when it is below it."""
    def said(p):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            inf.n_for_power(0.5, power=p)
        return out.getvalue().split("with power ")[1].split(" at alpha")[0]
    got = [said(p) for p in (0.8, 0.999, 0.99996, 0.9999999, np.float32(0.99996), 0.123456)]
    how = [inf.n_for_power(0.5, power=p, show=False)["method"].split(">= ")[1] for p in (0.8, 0.9999999, 0.123456)]
    return got == ["80%", "99.9%", "99.996%", "99.99999%", "99.996%", "12.35%"] and how == ["0.8", "0.9999999", "0.1235"], (got, how)


check("n_for_power prints the target power with 4 significant digits, or with those it takes not to round it to 100% (99.996%), and names the same "
      "target in its method", _target)


def _masked():
    pc = inf.power_curve
    m = pc(np.ma.masked_array([0.5, 0.7], mask=[True, False]), 10, show=False)["power"].tolist()
    k = pc(0.5, np.ma.masked_array([10, 20], mask=[True, False]), show=False)["power"].tolist()      # already NaN in v2.12.39
    p = pc([0.5, 0.7], [10, 20], show=False)["power"]
    w = pc(np.ma.masked_array([1, 2], mask=[True, False]), 10, show=False)["power"].tolist()          # masked whole numbers
    pe = pc(0.7, 10, show=False)["power"].iloc[0]
    pn = pc(0.5, 20, show=False)["power"].iloc[0]
    return (math.isnan(w[0]) and w[1] > 0.9 and math.isnan(m[0]) and abs(m[1] - pe) < 1e-15 and math.isnan(k[0]) and abs(k[1] - pn) < 1e-15 and 0 < p.min() < p.max() < 1), (m, k)


check("a masked effect in power_curve is a NaN in its row and the other rows are the power of their own values (a masked effect gave 1.0; "
      "a masked n gave a NaN already)", _masked)


def _limit():
    """max_n = inf with a power that is never reached stops at 2**53 with a ValueError (it was an OverflowError); a max_n that is reached still is
    refused with its own number; a finite max_n above 2**53 stops at 2**53, and says both."""
    nf = inf.n_for_power
    a = _msg(nf, effect=0.5, alternative="less", max_n=math.inf)
    b = _msg(nf, effect=-0.5, alternative="greater", max_n=math.inf)
    c = _msg(nf, effect=0.5, alternative="less", max_n=10 ** 30)
    d = _msg(nf, effect=0.5, alternative="less", max_n=1000)
    e = _msg(nf, effect=0.5, alternative="less")
    want = "power 0.8 not reached with n up to 9007199254740992, where the search stops (max_n = %s)"
    return (a == want % "inf" and b == want % "inf" and c == want % (10 ** 30) and d == "power 0.8 not reached with n up to max_n = 1000"
            and e == "power 0.8 not reached with n up to max_n = 1000000"
            and nf(0.003, max_n=math.inf, show=False)["n"] == 1744193), (a, b, c, d, e)


check("n_for_power with max_n = inf and a one-sided test of the other side (it never reaches the power; it was an OverflowError) stops at "
      "2**53 with a ValueError that says so, as does a max_n of 10**30; a max_n that is reached is named as before; 0.003 SD with max_n = inf "
      "still gives the 1744193 of the v2.12.39 test", _limit)


def _nan_power():
    """The search no longer ends at its start when the power it reads is a NaN (it ended at n = 3 with a power of NaN)."""
    real, calls = inf.power_curve, [0]

    def bad(*a, **k):
        calls[0] += 1
        out = real(*a, **k)
        out["power"] = float("nan")
        return out
    inf.power_curve = bad
    try:
        text = _msg(inf.n_for_power, effect=0.5)
    finally:
        inf.power_curve = real
    return text.startswith("n_for_power: the power at n = 2 is not a number") and calls[0] == 1, (text, calls[0])


check("a power that comes back NaN stops the search with a ValueError at its first n, after one call (`NaN < power` is False: it ended there "
      "with n = 3 and a NaN)", _nan_power)

# ---------------------------------------------------------------------------------- 3. what both functions accepted, the same
check("n_for_power gives, in each of the 720 sets of arguments it accepted in v2.12.39 (three designs, three alternatives, z and t, four "
      "effects, three powers, three alphas, ratios 1, 2 and 0.5, but for the one-sided tests of the other side), the same n, n_total and power (to 5 decimals): the SHA-256 of the table is that "
      "taken from the tree of v2.12.39", lambda: (_digest(_n_grid()) == N_GRID, _digest(_n_grid())))
check("power_curve gives the same power (5 decimals) in each of the 2304 cells of a grid (4 effects x 4 n, in 144 combinations of design, alternative, test, sd, alpha "
      "and ratio) as v2.12.39: the SHA-256 of the table is that taken from the tree of v2.12.39",
      lambda: (_digest(_curve_grid()) == CURVE_GRID, _digest(_curve_grid())))
check("both give what they gave in v2.12.39 far from those values too, in 120 sets: sd of 0.01 and 300, ratio of 0.2 and 25, a target of 0.3, "
      "0.55 and 0.99, alpha of 0.05 and 0.4 (n, n_total, d and the powers to 5 decimals)", lambda: (_digest(_wide_grid()) == WIDE_GRID, _digest(_wide_grid())))

# ---------------------------------------------------------------------------------- 4. nothing else changed
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.40", lambda: (
        mkt["version"] == "2.12.40" and cl.split("\n## ", 2)[1].startswith("v2.12.40 — ")))

    def _same_package():
        h, n = _package()
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            same = all(z.read(f).replace(b"\r\n", b"\n") == raw(f) for f in (REP, INF))
        return (n == 66 and h == PACKAGE and same), (n, h, same)

    check("the package is that of v2.12.39 but for the version number, the clause of the last line of deliverable_check and the text between "
          "the constant that precedes power_curve and the integral after n_for_power in inference.py: the 66 files of the scripts, the "
          "references, SKILL.md, the entry points, the hooks and the agents, with the first two undone and that part of inference.py "
          "taken out, have the SHA-256 of that release (of all of them); the two files that changed are in the packed skill as they are here",
          _same_package)
else:
    print("SKIP the files of v2.12.39: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
