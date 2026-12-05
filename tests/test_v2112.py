"""v2.11.2: the statistics entry point makes the agent compute with the skill's functions, and the proportion functions
check their inputs.

- statistics/SKILL.md (the entry point `econometrics:statistics`, Claude Code only): a first item says that every
  number comes from the skill's functions, never from statsmodels, scipy or a hand formula, with a one-line command
  that runs inference.proportion_ci from the folder the Skill tool names; the command is extracted from the text and
  run here; the description is unchanged (registry of pairs in tests/skillmd_changes.py);
- inference.proportion_test refuses a count outside [0, nobs], a non-whole count, nobs < 1 and alpha outside (0, 1),
  in the one- and two-sample forms (it truncated 4.7 to 4 and gave a silent 0 for x < 0: review r1-A of v2.11.1, A7);
  proportion_ci and n_for_proportion refuse alpha outside (0, 1), and n_for_proportion a margin outside (0, 1) and a
  guessed p outside [0, 1]. Each limit is checked on both sides.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import inference  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def refuses(f, *a, match="", **k):
    """True when f(*a, **k) raises a ValueError whose message contains `match` (the skill's own message, not a
    library error: lesson of v2.9.0)."""
    try:
        f(*a, **k)
    except ValueError as e:
        return match in str(e)
    return False


def accepts(f, *a, **k):
    try:
        f(*a, **k)
        return True
    except Exception:   # noqa: BLE001
        return False


# ----------------------------------------------------------------------------- 1. proportion_test: one sample
PT = inference.proportion_test
CNT = "need 0 <= count <= nobs and nobs >= 1"
WHOLE = "must be a whole number"
ALPHA = "alpha must be strictly between 0 and 1"
check("one sample: count -1 refused, count 0 accepted (lower edge of the count)",
      refuses(PT, -1, 10, value=0.5, show=False, match=CNT) and accepts(PT, 0, 10, value=0.5, show=False))
check("one sample: count = nobs accepted, nobs + 1 refused (upper edge)",
      accepts(PT, 10, 10, value=0.5, show=False) and refuses(PT, 11, 10, value=0.5, show=False, match=CNT))
check("one sample: nobs 0 refused, nobs 1 accepted",
      refuses(PT, 0, 0, value=0.5, show=False, match=CNT) and accepts(PT, 0, 1, value=0.5, show=False)
      and accepts(PT, 1, 1, value=0.5, show=False))
check("one sample: a non-whole count (4.7) or nobs (10.5) is refused, not truncated; whole floats (4.0) and numpy "
      "integers are accepted",
      refuses(PT, 4.7, 10, value=0.5, show=False, match=WHOLE) and refuses(PT, 4, 10.5, value=0.5, show=False, match=WHOLE)
      and refuses(PT, np.nan, 10, value=0.5, show=False, match=WHOLE)
      and refuses(PT, "4", 10, value=0.5, show=False, match=WHOLE) and refuses(PT, True, 10, value=0.5, show=False, match=WHOLE)
      and accepts(PT, 4.0, 10, value=0.5, show=False) and accepts(PT, np.int64(4), np.int64(10), value=0.5, show=False))
a = PT(4.0, 10, value=0.3, show=False)
b = PT(4, 10, value=0.3, show=False)
check("one sample: a whole float gives the same result as the integer, and the exact p is the binomial one",
      a["p"] == b["p"] and a["ci_low"] == b["ci_low"] and abs(b["p"] - stats.binomtest(4, 10, 0.3).pvalue) < 1e-15)
check("one sample: alpha 0 and 1 refused; 1e-9 and 0.999 accepted (both sides of each edge)",
      refuses(PT, 3, 10, value=0.5, alpha=0, show=False, match=ALPHA)
      and refuses(PT, 3, 10, value=0.5, alpha=1, show=False, match=ALPHA)
      and refuses(PT, 3, 10, value=0.5, alpha=np.nan, show=False, match=ALPHA)
      and refuses(PT, 3, 10, value=0.5, alpha=None, show=False, match=ALPHA)
      and accepts(PT, 3, 10, value=0.5, alpha=1e-9, show=False)
      and accepts(PT, 3, 10, value=0.5, alpha=0.999, show=False))
r = PT(3, 10, value=0.5, alpha=1e-9, show=False)
check("one sample: with alpha 1e-9 the interval is finite and inside [0, 1]",
      np.isfinite(r["ci_low"]) and np.isfinite(r["ci_high"]) and 0 <= r["ci_low"] < r["ci_high"] <= 1)
check("one sample: nobs given as a list with a scalar count is refused with the skill's message",
      refuses(PT, 3, [10, 10], value=0.5, show=False, match="lists of length 2"))

# ----------------------------------------------------------------------------- 2. proportion_test: two samples
check("two samples: each count at each edge (-1 refused, 0 and n accepted, n + 1 refused), in each slot",
      all(refuses(PT, c, [10, 12], show=False, match=CNT) for c in ([-1, 5], [5, -1], [11, 5], [5, 13]))
      and all(accepts(PT, c, [10, 12], show=False) for c in ([0, 5], [5, 0], [10, 5], [5, 12])))
check("two samples: nobs 0 refused in either slot; non-whole counts refused; wrong shapes refused",
      refuses(PT, [0, 5], [0, 12], show=False, match=CNT) and refuses(PT, [5, 0], [10, 0], show=False, match=CNT)
      and refuses(PT, [4.5, 5], [10, 12], show=False, match=WHOLE)
      and refuses(PT, [5, 6], [10, 12.2], show=False, match=WHOLE)
      and refuses(PT, [1, 2, 3], [4, 5, 6], show=False, match="count=[x1, x2]")
      and refuses(PT, [[1, 2]], [[4, 5]], show=False, match="count=[x1, x2]"))
check("two samples: alpha 0 and 1.2 refused, 0.05 accepted",
      refuses(PT, [5, 6], [10, 12], alpha=0, show=False, match=ALPHA)
      and refuses(PT, [5, 6], [10, 12], alpha=1.2, show=False, match=ALPHA)
      and accepts(PT, [5, 6], [10, 12], alpha=0.05, show=False))
a = PT([5.0, 7.0], [10.0, 12.0], show=False)
b = PT([5, 7], [10, 12], show=False)
tab = np.array([[5, 5], [7, 5]])
check("two samples: whole floats give the integer result; Fisher's p is scipy's on the same table",
      a["p"] == b["p"] and a["ci_low"] == b["ci_low"] and abs(b["p_fisher"] - stats.fisher_exact(tab).pvalue) < 1e-15)

# ----------------------------------------------------------------------------- 3. the sibling functions (lesson v2.6.12)
PC, NP = inference.proportion_ci, inference.n_for_proportion
check("proportion_ci: alpha 0 and 1 refused, 1e-9 and 0.999 accepted; its count check is unchanged",
      refuses(PC, 3, 10, alpha=0, show=False, match=ALPHA) and refuses(PC, 3, 10, alpha=1, show=False, match=ALPHA)
      and accepts(PC, 3, 10, alpha=1e-9, show=False) and accepts(PC, 3, 10, alpha=0.999, show=False)
      and refuses(PC, 11, 10, show=False, match="need 0 <= count <= nobs"))
MARGIN = "margin must be strictly between 0 and 1"
check("n_for_proportion: margin 0 and 1 refused (5 for '5 points' too), 1e-6 and 0.999 accepted",
      refuses(NP, 0, match=MARGIN) and refuses(NP, 1, match=MARGIN) and refuses(NP, 5, match=MARGIN)
      and refuses(NP, np.nan, match=MARGIN) and accepts(NP, 1e-6) and accepts(NP, 0.999))
check("n_for_proportion: guessed p -0.01 and 1.01 refused, 0 and 1 accepted; alpha 0 and 1 refused",
      refuses(NP, 0.05, p=-0.01, match="guessed proportion") and refuses(NP, 0.05, p=1.01, match="guessed proportion")
      and accepts(NP, 0.05, p=0) and accepts(NP, 0.05, p=1)
      and refuses(NP, 0.05, alpha=0, match=ALPHA) and refuses(NP, 0.05, alpha=1, match=ALPHA))
z = stats.norm.ppf(0.975)
check("n_for_proportion: the worst case at 5 points is ceil(z^2/4/0.05^2) = 385, and 367 with p = 47/120",
      NP(0.05)["n"] == int(np.ceil(z ** 2 * 0.25 / 0.0025)) == 385
      and NP(0.05, p=47 / 120)["n"] == int(np.ceil(z ** 2 * (47 / 120) * (73 / 120) / 0.0025)) == 367)

# ----------------------------------------------------------------------------- 4. the statistics entry point
import hashlib  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402

import yaml  # noqa: E402

import skillmd_changes as SC  # noqa: E402

GATE = ROOT / "econometrics" / "statistics"
gate = read("econometrics/statistics/SKILL.md")
head, body = gate.split("---", 2)[1:]
desc = yaml.safe_load(head)["description"]
check("the entry point's description is the v2.11.1 one (what fires it is unchanged)",
      hashlib.sha256(desc.encode()).hexdigest() == "0f05d039c39f5a860a49d96fffac89c1214cf5df5265d5b01af2117c23aa4272")
undone, bad = SC.undo_since(gate, "statistics/SKILL.md", "2.11.1")
check("the entry point minus the documented v2.11.2 pair is the v2.11.1 file: the rule and the intro are the only change",
      not bad and SC.STAT_RULE not in undone and "It holds no instructions of its own" in undone
      and gate.count(SC.STAT_RULE) == 1, str(bad))
check("the rule comes before the numbered steps, and step 1 still loads the main skill",
      body.index("**Every number comes from the skill's functions") < body.index("\n1. Load the main skill now:")
      and "econometrics:econometrics" in body.split("\n1. ", 1)[1].split("\n2. ", 1)[0])
check("the rule forbids computing with statsmodels, scipy or a hand formula, says 'even in a one-line answer', and says "
      "that a delivered script uses the locator block, never this path",
      all(w in SC.STAT_RULE for w in ("Do not compute it with statsmodels, scipy or a hand formula",
                                       "even in a one-line answer", "starts with the main skill's locator block",
                                       "never with this path", "still do the steps below")))
blocks = re.findall(r"```\n(.*?)\n```", body, re.S)
check("the rule holds exactly one command block", len(blocks) == 1, str(blocks))
cmd = blocks[0] if blocks else ""
argv = shlex.split(cmd) if cmd else []
check("the command is `py -c <code>` once split by a POSIX shell (the quotes are balanced)",
      len(argv) == 3 and argv[:2] == ["py", "-c"], str(argv))
code = argv[2].replace("<base directory>", str(GATE)) if len(argv) == 3 else ""
run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT.parent),
                     env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}) if code else None
out = run.stdout if run else ""
check("the command, with the entry point's folder as base directory (a path with spaces on the Windows job), runs "
      "inference.proportion_ci from the skill and prints Wilson [0.7575, 1] for 12 of 12",
      run is not None and run.returncode == 0 and "95% CI [0.7575, 1]" in out and re.search(r"wilson\s+0\.7575\s+1\.0000", out) is not None,
      (run.stderr[-500:] if run else "") + out[-300:])
res = inference.proportion_ci(12, 12, show=False)
check("what the rule says of the skill holds: Wilson's upper limit is exactly 1 and Wald collapses to the point 1",
      res["ci_high"] == 1.0 and res["table"].loc["wald", "ci_low"] == res["table"].loc["wald", "ci_high"] == 1.0)
try:
    from statsmodels.stats.proportion import proportion_confint
    import statsmodels
    sm_hi = proportion_confint(12, 12, method="wilson")[1]
    check(f"what the rule says of statsmodels holds (statsmodels {statsmodels.__version__}): its Wilson upper limit at "
          "12 of 12 is below 1 (0.9999999999999999)", sm_hi < 1.0 and abs(sm_hi - 1) < 1e-15, repr(sm_hi))
except ImportError:
    check("statsmodels is installed (the rule names it)", False)
check("the command names only paths and functions that exist: ../scripts/inference.py and proportion_ci",
      "/../scripts" in cmd and (ROOT / "econometrics" / "scripts" / "inference.py").exists()
      and "inference.proportion_ci(" in cmd and callable(inference.proportion_ci))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
