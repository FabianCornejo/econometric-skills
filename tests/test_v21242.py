"""v2.12.42: state_space.unobserved_components gives an interval of the smoothed level that does not treat the variances as known (SS-04 of the
backlog) and reads the index of y (SS-05). The checks of the function itself are in tests/test_state_space.py (the blocks "v2.12.42"). Here: what
the texts of the release say, each measured number against the other places that give it; the example of the reference run as written; and that
nothing else of the package changed.

Run from the repository root:  python3 tests/test_v21242.py
With --print-hashes it prints the constants for the tree it is in (they were taken from the tree of v2.12.41).
"""
import ast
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
import reporting  # noqa: E402
import state_space as ss  # noqa: E402

warnings.simplefilter("ignore")
ok = []


def check(name, cond, info=""):
    try:
        cond = cond() if callable(cond) else cond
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


REP, SSP, SSR = "econometrics/scripts/reporting.py", "econometrics/scripts/state_space.py", "econometrics/references/state-space-regimes.md"

# ---------------------------------------------------------------------------------- the package without what this release changed
TOUCHED = {"unobserved_components", "level_change", "_lc_spacing", "_lc_read"}                        # functions that v2.12.41 had and this release edits
NEW = {"_lc_contrasts", "_lc_identified", "_lc_ready", "_lc_path", "_lc_quantiles", "_uc_level_interval", "_uc_spacing", "_LC_NOINFO",
       "_lc_unused", "_lc_constant", "_LC_FLAT", "_UC_NO_INTERVAL",
       "_uc_apart", "_uc_cov", "_lc_names", "_uc_gls", "_uc_coefficients", "_UC_NEAR", "_UC_AWAY", "_UC_RATIO"}


def _rest(rel):
    """What should be as in v2.12.41: every function and constant of state_space.py but the ones named above, the reference without its section
    1b, reporting.py with the version number undone, and every other file as it is."""
    text = read(rel)
    if rel == SSP:
        lines = text.split("\n")
        out = []
        for nd in ast.parse(text).body:
            name = getattr(nd, "name", None) or (nd.targets[0].id if isinstance(nd, ast.Assign) and isinstance(nd.targets[0], ast.Name) else "")
            if name not in TOUCHED | NEW:
                out.append("\n".join(lines[nd.lineno - 1:nd.end_lineno]))
        text = "\n".join(out)
    elif rel == SSR:
        text = text[:text.index("## 1b")] + text[text.index("## 2. Pairs trading"):]
    elif rel == REP:
        text = re.sub(r'SKILL_VERSION = "[\d.]+"', "SKILL_VERSION", text)
    return text.encode()


PARTS = ("scripts", "references", "statistics", "modes", "hooks", "agents")
FILES = sorted({p.relative_to(ROOT).as_posix() for d in PARTS for p in (ROOT / "econometrics" / d).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})


def _package():
    h = hashlib.sha256()
    for f in FILES:
        h.update(f.encode() + b"\0" + hashlib.sha256(_rest(f) if f in (SSP, SSR, REP) else raw(f)).digest())
    return h.hexdigest(), len(FILES)


if "--print-hashes" in sys.argv:
    print("PACKAGE", _package())
    sys.exit(0)

PACKAGE = "1dcf15785ae63414e64cb4e2b1af1ea9ed2c84f4501c78ed52fd1ac983bec628"                      # taken from the tree of v2.12.41 with --print-hashes

mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 42)
entry = cl.split("## v2.12.42 — ", 1)[1].split("\n## v2.12.41 — ", 1)[0] if "## v2.12.42 — " in cl else ""
mark = re.compile("<<[a-zA-Z0-9_]+>>")                                          # how a number still to be filled in was written
check("version 2.12.42 or later in reporting.py and the marketplace; the v2.12.42 entry of the CHANGELOG exists, before v2.12.41's; no "
      "placeholder is left in it, in the package, in the tests or in the diaries", lambda: (
          min(version(reporting.SKILL_VERSION), version(mkt["version"])) >= (2, 12, 42) and entry != "" and cl.index("## v2.12.42 — ") < cl.index("## v2.12.41 — ")
          and not [f for f in FILES + ["CHANGELOG.md", "VALIDATION.md", "README.md", "tests/test_state_space.py"] if mark.search(read(f))],
          (reporting.SKILL_VERSION, mkt["version"], [f for f in FILES + ["CHANGELOG.md", "VALIDATION.md", "README.md", "tests/test_state_space.py"] if mark.search(read(f))])))

flat = lambda s: " ".join(s.split())                                            # noqa: E731
doc = flat(ss.unobserved_components.__doc__ or "")
ssr = flat(read(SSR))
val = [ln for ln in read("VALIDATION.md").splitlines() if ln.startswith("| `state_space.unobserved_components` |")][0]
g = np.random.default_rng(4242)
months = pd.period_range("2019-01", periods=72, freq="M")
level = 50 + np.cumsum(g.normal(0, 0.5, 72))
y = pd.Series(level + np.tile(g.normal(0, 2, 12), 6) + g.normal(0, 1, 72), index=months)
x = pd.Series(np.cumsum(g.normal(size=72)), index=months, name="x")


def run(*a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return ss.unobserved_components(*a, **{"show": False, **k})


# ---------------------------------------------------------------------------------- 1. the measured numbers in every place
def _numbers():
    band = [w for w in run(y, exog=x)["warnings"] if w["message"].startswith("the bands of the states")]
    days = pd.Series(y.to_numpy(), index=pd.date_range("2024-01-01", periods=72)).drop(pd.Timestamp("2024-01-20"))
    idx = [w for w in run(days)["warnings"] if w["message"].startswith("the dates of y are not equally spaced")]
    if len(band) != 1 or len(idx) != 1:
        return False, (len(band), len(idx))
    want = {"held": re.search(r"it held the true level in (\d+% to \d+%) of series, and its median width was (\S+ to \S+) times", doc).groups(),
            "ar1": re.search(r"AR\(1\) of 0\.5 it held in (\d+% to \d+%)", doc).groups(),
            "reg": re.search(r"random walk it held in (\d+% to \d+%) with n = 40 and 80 and in (\d+% to \d+%) with n = 200", doc).groups(),
            "step": re.search(r"a dummy of 0 and 1, in (\d+% to \d+%) with n = 80 and (\d+% to \d+%) with n = 200", doc).groups(),
            "far": re.search(r"mean is 20 times its SD, in (\d+%) and (\d+%)", doc).groups(),
            "drift": re.search(r"drifts by one SD of the error per date in (\d+% to \d+%)", doc).groups(),
            "said": re.search(r"WARNING came in (\d+% to \d+%) of series \(n = 40 to 200; (\d+%) with 500\)", doc).groups(),
            "idx": re.search(r"next to the block held the true level in (\d+% to \d+%) of series \((\d+% to \d+%) with those months as rows with NaN\); with a "
                             r"seasonal of period 12 and 6 months out, in (\d+% to \d+%) \((\d+% to \d+%)\), with the variance of the level (\d+) times", doc).groups()}
    places = {"held": (ssr, entry, val), "ar1": (ssr, entry, val), "reg": (ssr, entry, band[0]["message"]), "idx": (ssr, entry, idx[0]["action"]),
              "step": (ssr, entry, band[0]["message"]), "far": (ssr, entry, band[0]["message"]), "drift": (ssr, entry), "said": (entry,)}
    gone = [(k, v, i) for k, vs in want.items() for v in vs for i, p in enumerate(places[k])
            if v not in p and not (k == "held" and v == want["held"][1] and i != 1)]           # the width is only in the docstring and the CHANGELOG
    return gone == [], gone


check("the measured numbers of the docstring of unobserved_components (the interval, with an AR(1) error and with a drift, the WARNING on that error, the band with three kinds "
      "of regressor, the index with a block of months out) are those of the reference, of the CHANGELOG, of VALIDATION.md and of the two NOTICEs that give them", _numbers)


# ---------------------------------------------------------------------------------- 2. the example of the reference, run as written
def _example():
    lines = [ln for ln in read(SSR).splitlines() if "stochastic_seasonal=False)" in ln and ln.startswith("uc = ")
             or ln.startswith('uc["states"][["level_smoothed", "level_smoothed_ci_low"')]
    ns = {"y": y, "unobserved_components": ss.unobserved_components}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(lines[0], ns)                                                      # noqa: S102
        last = eval(lines[1], ns)                                               # noqa: S307
    return (len(lines) == 2 and last["level_smoothed_ci_low"] < last["level_smoothed"] < last["level_smoothed_ci_high"]
            and last["level_smoothed_ci_low"] <= level[-1] <= last["level_smoothed_ci_high"]), (lines, dict(last), level[-1])


check("state-space-regimes.md section 1b: the two lines of the interval of the level, run as written on six years of a monthly series with a "
      "seasonal, give the last level with an interval around it that holds the simulated one", _example)

# ---------------------------------------------------------------------------------- 3. the docstring names what comes back
check("the docstring of unobserved_components names the two columns and the key of `used`, and no text still says that no function corrects "
      "the band of one date", lambda: (
          all(w in doc for w in ('"level_smoothed_ci_low", "level_smoothed_ci_high"', '"level_interval"')) and "No function corrects" not in doc + ssr
          and {"level_smoothed_ci_low", "level_smoothed_ci_high"} <= set(run(y, exog=x)["states"].columns)))

check("the docstring, the reference and the CHANGELOG send to least squares only with a constant level, no latent AR and no seasonal or a fixed one, as the NOTICE does",
      lambda: all(re.search(r"no latent AR,? and no seasonal or a fixed one,? (take|least squares)", p) and len(re.findall("(?<!generalized )least squares", p)) == 1
                  for p in (doc, flat(read(SSR).split("## 1b")[1].split("## 2.")[0]), flat(entry))), [len(re.findall("(?<!generalized )least squares", p)) for p in (doc, flat(entry))])

# ---------------------------------------------------------------------------------- 4. nothing else changed
if CURRENT:
    check("this release: the marketplace and the top of the CHANGELOG say 2.12.42", lambda: (
        mkt["version"] == "2.12.42" and cl.split("\n## ", 2)[1].startswith("v2.12.42 — ")))

    def _same_package():
        h, n = _package()
        with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
            same = all(z.read(f).replace(b"\r\n", b"\n") == raw(f) for f in (SSP, SSR, REP))
        return (n == 66 and h == PACKAGE and same), (n, h, same)

    check("the package is that of v2.12.41 but for what this release changed: the 66 files have the SHA-256 of that release (of all of them) "
          "without the version number, without section 1b of the reference and without the functions of state_space.py that the release edits "
          "or adds; the three files that changed are in the packed skill as they are here", _same_package)
else:
    print("SKIP the files of v2.12.41: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
