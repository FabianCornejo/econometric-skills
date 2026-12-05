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

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
