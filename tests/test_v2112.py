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
check("proportion_ci: alpha 0 and 1 refused, 1e-9 and 0.999 accepted; a count above nobs refused",
      refuses(PC, 3, 10, alpha=0, show=False, match=ALPHA) and refuses(PC, 3, 10, alpha=1, show=False, match=ALPHA)
      and accepts(PC, 3, 10, alpha=1e-9, show=False) and accepts(PC, 3, 10, alpha=0.999, show=False)
      and refuses(PC, 11, 10, show=False, match=CNT))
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

# ----------------------------------------------------------------------------- 3b. review r1 of v2.11.2 (S3-1 to S3-5)
from decimal import Decimal  # noqa: E402
from fractions import Fraction  # noqa: E402

import pandas as pd  # noqa: E402

base_r = PT(4, 10, value=0.3, show=False)
same = lambda r: r["p"] == base_r["p"] and r["ci_low"] == base_r["ci_low"] and r["ci_high"] == base_r["ci_high"]  # noqa: E731
check("whole numbers of every kind give the integer result: a 0-d array, Decimal('4'), Fraction(4), numpy and pandas "
      "integers (they were accepted in v2.11.1; the first draft refused the first two)",
      all(same(PT(c, 10, value=0.3, show=False)) for c in (np.array(4), Decimal("4"), Fraction(4), np.int32(4),
                                                         pd.Series([4]).iloc[0], np.float32(4.0))))
check("non-whole Decimal and Fraction, inf, nan, None, a dict and a ragged list are refused with the skill's message",
      refuses(PT, Decimal("4.5"), 10, value=0.3, show=False, match=WHOLE)
      and refuses(PT, Fraction(9, 2), 10, value=0.3, show=False, match=WHOLE)
      and refuses(PT, 3, np.inf, value=0.3, show=False, match=WHOLE) and refuses(PT, 3, float("nan"), value=0.3,
                                                                                    show=False, match=WHOLE)
      and refuses(PT, None, 10, value=0.3, show=False, match=WHOLE)
      and refuses(PT, [5, [7]], [10, 10], show=False, match=WHOLE)
      and refuses(PT, {1: 2}, [3, 4], show=False, match="count=[x1, x2]"))
check("counts above 2**63 - 1 are refused with the skill's message (10**400 gave an OverflowError, and 1e20 a TypeError "
      "of scipy's Clopper-Pearson: reviews r1 and r2); 2**63 - 1 is accepted",
      refuses(PT, 10 ** 400, 10 ** 401, value=0.3, show=False, match="too large")
      and refuses(PC, 3e19, 1e20, show=False, match="too large")
      and inference._check_counts(5, 2 ** 63 - 1) == (5, 2 ** 63 - 1)
      and refuses(inference._check_counts, 5, 2 ** 63, match="too large"))
check("a set, a generator or a dict as the two counts is refused (no order; review r2): only lists, tuples, arrays and "
      "Series", refuses(PT, {12, 7}, [40, 41], show=False, match="count=[x1, x2]")
      and refuses(PT, (x for x in (5, 7)), [10, 12], show=False, match="count=[x1, x2]")
      and accepts(PT, np.array([5, 7]), pd.Series([10, 12]), show=False))
import bayes  # noqa: E402
import simulation  # noqa: E402
check("bayes.beta_binomial and simulation.demo_credible_coverage refuse a cred within 1e-15 of 0 or 1 with a message on "
      "cred, not on alpha (review r2, S3-2); 0.95 and 0.999999 work",
      refuses(bayes.beta_binomial, 3, 20, cred=0.9999999999999999, match="cred must be")
      and refuses(bayes.beta_binomial, 3, 20, cred=1e-17, match="cred must be")
      and refuses(simulation.demo_credible_coverage, n=5, thetas=[0.3], cred=1e-17, match="cred must be")
      and accepts(bayes.beta_binomial, 3, 20, cred=0.999999, show=False))
big = 2 ** 53 + 1
check("the count check keeps large integers exact (the first draft's int(float(v)) lost the last unit above 2**53; "
      "checked on the helper, since Fisher's exact test on such counts takes minutes)",
      inference._check_counts(big, big + 2) == (big, big + 2) and inference._check_counts(np.int64(big), big + 2)[0] == big)
check("alpha below about 1e-16 (where 1 - alpha/2 rounds to 1 and z is infinite) is refused in the three functions; "
      "1e-15 is accepted; Decimal('0.05') works; '0.05' is refused with the skill's message",
      refuses(PT, 3, 10, value=0.5, alpha=1e-17, show=False, match=ALPHA)
      and refuses(PC, 3, 10, alpha=1e-17, show=False, match=ALPHA) and refuses(NP, 0.05, alpha=1e-17, match=ALPHA)
      and accepts(PT, 3, 10, value=0.5, alpha=1e-15, show=False) and accepts(PC, 3, 10, alpha=1e-15, show=False)
      and PT(3, 10, value=0.5, alpha=Decimal("0.05"), show=False)["ci_low"] == PT(3, 10, value=0.5, show=False)["ci_low"]
      and refuses(PT, 3, 10, value=0.5, alpha="0.05", show=False, match=ALPHA))
check("n_for_proportion: None or a string as margin is refused with the skill's message; population below 1 or above "
      "2**63 - 1 is refused (-100 gave n = -135), inf means an infinite population as before, 1 and 10,000 accepted (370)",
      refuses(NP, None, match=MARGIN) and refuses(NP, "0.05", match=MARGIN)
      and refuses(NP, 0.05, population=-100, match="population must be between 1")
      and refuses(NP, 0.05, population=0, match="population must be between 1")
      and refuses(NP, 0.05, population=10 ** 400, match="population must be between 1")
      and NP(0.05, population=float("inf"))["n"] == 385
      and accepts(NP, 0.05, population=1) and NP(0.05, population=10000)["n"] == 370)
check("proportion_ci uses the same count check as proportion_test: 4.7, inf and True are refused; whole floats and "
      "numpy integers accepted with the same numbers",
      refuses(PC, 4.7, 10, show=False, match=WHOLE) and refuses(PC, np.inf, np.inf, show=False, match=WHOLE)
      and refuses(PC, True, 1, show=False, match=WHOLE)
      and PC(4.0, 10.0, show=False)["ci_low"] == PC(np.int64(4), 10, show=False)["ci_low"] == PC(4, 10, show=False)["ci_low"])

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
check("the rule forbids computing with statsmodels, scipy or a hand formula, says 'even in a one-line answer', names the "
      "'Base directory for this skill' line, python3 off Windows and the environment section when neither starts, and says that a "
      "delivered script uses the locator block, never this path",
      all(w in SC.STAT_RULE for w in ("Do not compute it with statsmodels, scipy or a hand formula",
                                       "even in a one-line answer", "starts with the main skill's locator block",
                                       "never with this path", "still do the steps below",
                                       '"Base directory for this skill" line above', "`python3` instead of `py`",
                                       "follow the environment section of the main skill")))
blocks = re.findall(r"```\n(.*?)\n```", body, re.S)
check("the rule holds exactly one command block", len(blocks) == 1, str(blocks))
cmd = blocks[0] if blocks else ""
argv = shlex.split(cmd) if cmd else []
check("the command is `py -c <code> <base directory>` once split by a POSIX shell (the quotes are balanced; the path "
      "is an argument, not inside the code, so a quote in it cannot break the code: review r1, S3-7)",
      len(argv) == 4 and argv[:2] == ["py", "-c"] and argv[3] == "<base directory>" and "<base directory>" not in argv[2]
      and "<k>" in argv[2] and "<n>" in argv[2], str(argv))
code = argv[2].replace("<k>", "12").replace("<n>", "12") if len(argv) == 4 else ""
# a base directory like the one Claude Code names, under a folder with a space, an accent and an apostrophe
import os  # noqa: E402
import tempfile  # noqa: E402

tmp = Path(tempfile.mkdtemp())
base = tmp / "Fabian O'Brien ação" / "statistics"
base.mkdir(parents=True)
shutil_ = __import__("shutil")
shutil_.copytree(ROOT / "econometrics" / "scripts", base.parent / "scripts", ignore=shutil_.ignore_patterns("__pycache__"))
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
run = subprocess.run([sys.executable, "-c", code, str(base)], capture_output=True, text=True, cwd=str(tmp), env=env) \
    if code else None
out = run.stdout if run else ""
check("the command, run with a base directory whose path has a space, an accent and an apostrophe, runs "
      "inference.proportion_ci from the skill and prints Wilson [0.75751, 1] for 12 of 12 (until v2.12.32: 0.7575)",
      run is not None and run.returncode == 0 and "95% CI [0.75751, 1]" in out
      and re.search(r"wilson\s+0\.75751\s+1\.0000", out) is not None, (run.stderr[-500:] if run else "") + out[-300:])
bash = shutil_.which("bash")
if bash and os.name != "nt":
    line = cmd.replace("<k>", "12").replace("<n>", "12").replace("<base directory>", str(base)).replace(
        "py -c", shlex.quote(sys.executable) + " -c", 1)
    rb = subprocess.run([bash, "-c", line], capture_output=True, text=True, cwd=str(tmp), env=env)
    check("the same command typed into bash (the line of the entry point, the path pasted between its double quotes) "
          "prints the same interval", rb.returncode == 0 and "95% CI [0.75751, 1]" in rb.stdout, rb.stderr[-400:])
else:
    print("SKIP the bash check (no bash, or Windows)")
shutil_.rmtree(tmp, ignore_errors=True)
res = inference.proportion_ci(12, 12, show=False)
check("what the rule says of the skill holds: Wilson's upper limit is exactly 1, and its Wald interval also collapses to "
      "the point 1 (the rule says 'in any library')",
      res["ci_high"] == 1.0 and res["table"].loc["wald", "ci_low"] == res["table"].loc["wald", "ci_high"] == 1.0)
try:
    from statsmodels.stats.proportion import proportion_confint
    import statsmodels
    sm_hi = proportion_confint(12, 12, method="wilson")[1]
    sm_w = proportion_confint(12, 12, method="normal")
    check(f"what the rule says of statsmodels holds (statsmodels {statsmodels.__version__}): its Wilson upper limit at "
          "12 of 12 is below 1 (0.9999999999999999), and its Wald interval is the point 1",
          sm_hi < 1.0 and abs(sm_hi - 1) < 1e-15 and tuple(sm_w) == (1.0, 1.0), (repr(sm_hi), sm_w))
except ImportError:
    check("statsmodels is installed (the rule names it)", False)
check("the command names only paths and functions that exist: ../scripts/inference.py and proportion_ci",
      "/../scripts" in cmd and (ROOT / "econometrics" / "scripts" / "inference.py").exists()
      and "inference.proportion_ci(" in cmd and callable(inference.proportion_ci))
check("the rule no longer claims that scipy's Wilson differs at the edges (scipy's binomtest gives 1 exactly: review r1, "
      "S3-8); it names statsmodels' only", "statsmodels' Wilson upper limit" in SC.STAT_RULE
      and "they differ at the edges" not in SC.STAT_RULE)

# ----------------------------------------------------------------------------- 5. the two graders changed (D3)
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import corpora_v2111 as C11  # noqa: E402
import corpora_v2112 as K  # noqa: E402
import grader_changes as GC  # noqa: E402
import stored_corpora as ST  # noqa: E402  (the stored corpora of the four v2.11.1 graders, shared)

V2111 = json.loads(read("tests/data/v2112_patterns_v2111.json"))["patterns"]
R1S = json.loads(read("tests/data/v2112_r1_sets.json"))["sets"]
REAL = json.loads(read("tests/data/v2111_routing_answers.json"))["answers"]
node = shutil.which("node")
JS = ("const d=JSON.parse(require('fs').readFileSync(0,'utf8'));const p=new RegExp(d.pat,'i');"
      "console.log(JSON.stringify(d.items.map(t=>p.test(t))))")
EMPTY_ALT = r"\(\?:\||\|\)|\(\||\|\|"


def top_branches(p):
    """The alternatives of the outermost group after the sentence start: '<start>(?:A|B|...)'."""
    i = p.index("(?:", p.index(")") + 1) if p.startswith("(?:^") else p.index("(?:")
    depth, cur, out, j = 0, "", [], i + 3
    while j < len(p) - 1:
        ch = p[j]
        if ch == "\\":
            cur += p[j:j + 2]; j += 2; continue
        if ch == "[":
            k = j + 1
            while p[k] != "]" or p[k - 1] == "\\":
                k += 1
            cur += p[j:k + 1]; j = k + 1; continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "|" and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
        j += 1
    out.append(cur)
    return p[:i], out


for case in (K.SM, K.AML):
    folder = ROOT / "econometrics" / "evals" / "routing" / case
    g = yaml.safe_load((folder / "graders" / "answer.md").read_text(encoding="utf-8").split("---")[1])
    request = (folder / "prompt.md").read_text(encoding="utf-8").split("---", 2)[2]
    pat, old = re.compile(g["pattern"], re.I), re.compile(V2111[case], re.I)
    check(f"{case}: regex grader on the last message, case-insensitive, changed in v2.11.2 (the v2.11.1 pattern is kept "
          "in tests/data/v2112_patterns_v2111.json); no empty alternative; the request echoed back does not pass",
          g["type"] == "regex" and g["target"] == "last_message" and g.get("flags") == "i" and g["pattern"] != V2111[case]
          and not re.search(EMPTY_ALT, g["pattern"]) and not pat.search(request))
    rows = ST.stored(case)
    wrong_pass = [t for lab, t in rows if lab == "wrong" and pat.search(t)]
    check(f"{case}: no wrong answer of any stored corpus passes ({sum(l == 'wrong' for l, _ in rows)})", not wrong_pass,
          wrong_pass)
    right = [t for lab, t in rows if lab == "right"]
    rec, rec_old = (sum(bool(x.search(t)) for t in right) / len(right) for x in (pat, old))
    check(f"{case}: right answers of the stored corpora accepted: {rec:.1%} (v2.11.1: {rec_old:.1%}), never below v2.11.1",
          rec >= rec_old and rec >= {K.SM: 1.0, K.AML: 0.98}[case], (rec, rec_old))
    for part, good, bad, km, kf in (
            ("HELD", C11.HELD[case]["good"], C11.HELD[case]["bad"], None, None),
            ("HELD2", C11.HELD2[case]["good"], C11.HELD2[case]["bad"], None, None),
            ("HELD3 (written after the v2.11.2 graders)", K.HELD3[case]["good"], K.HELD3[case]["bad"],
             K.HELD3_KNOWN_MISSES[case], K.HELD3_KNOWN_FALSE_PASSES[case]),
            ("R1 (review r1-B of v2.11.1, with its dismissals)", C11.R1[case]["good"],
             C11.R1[case]["bad"] + C11.R1[case]["dismissals"], K.R1_KNOWN_MISSES[case], K.R1_KNOWN_FALSE_PASSES[case]),
            *[(f"review r1 of v2.11.2, set '{tag}'", R1S[tag][case]["right"], R1S[tag][case]["wrong"],
               getattr(K, f"R1V2112_{tag.upper()}_KNOWN_MISSES")[case],
               getattr(K, f"R1V2112_{tag.upper()}_KNOWN_FALSE_PASSES")[case]) for tag in ("conjunto", "sondas", "realistas",
                                                                               "r2conjunto")]):
        miss = [t for t in good if not pat.search(t)]
        fp = [t for t in bad if pat.search(t)]
        check(f"{case}: {part}: what is missed and accepted is exactly the known lists ({len(good)} right, {len(bad)} "
              "wrong)", miss == (km or []) and fp == (kf or []), (miss, fp))
    lost = [t for t in C11.R1[case]["good"] + C11.HELD[case]["good"] + C11.HELD2[case]["good"]
            if old.search(t) and not pat.search(t)]
    gained_wrong = [t for t in C11.R1[case]["bad"] + C11.HELD[case]["bad"] + C11.HELD2[case]["bad"]
                    if pat.search(t) and not old.search(t)]
    check(f"{case}: no right answer of the v2.11.1 sets accepted before is refused now, and no wrong one refused before "
          "is accepted now (dismissals apart)", not lost and not gained_wrong, (lost, gained_wrong))
    real = [a["answer"] for a in REAL.values() if a["case"] == case]
    check(f"{case}: the {len(real)} real answers of the routing rounds pass", len(real) >= 4 and all(pat.search(t) for t in real))
    items = ([t for _, t in rows] + real + [request] + C11.R1[case]["good"] + C11.R1[case]["bad"]
             + C11.R1[case]["dismissals"] + K.HELD3[case]["good"] + K.HELD3[case]["bad"]
             + [t for tag in R1S for k in ("right", "wrong") for t in R1S[tag][case][k]])
    if node:
        out = subprocess.run([node, "-e", JS], input=json.dumps({"pat": g["pattern"], "items": items}),
                             capture_output=True, text=True, encoding="utf-8")
        check(f"{case}: the same verdicts in JavaScript (the eval runner's engine) on all {len(items)} texts",
              out.returncode == 0 and json.loads(out.stdout) == [bool(pat.search(t)) for t in items], out.stderr[:300])
    else:
        print("SKIP JavaScript check: node not found")
    texts = {t for _, t in rows} | set(real) | set(C11.R1[case]["good"] + C11.R1[case]["bad"] + C11.R1[case]["dismissals"]
                                                  + C11.HELD[case]["good"] + C11.HELD[case]["bad"]
                                                  + C11.HELD2[case]["good"] + C11.HELD2[case]["bad"])
    texts |= {t for tag in R1S for k in ("right", "wrong") for t in R1S[tag][case][k]}
    changed = {t for t in texts if bool(old.search(t)) != bool(pat.search(t))}
    listed = {t for (c, t) in GC.CHANGES_2112 if c == case}
    check(f"{case}: tests/data/v2112_grader_changes.json lists exactly the stored sentences whose verdict changed "
          f"({len(changed)}), with the old and new verdicts right, and a reason for each",
          changed == listed and all(bool(old.search(t)) == GC.CHANGES_2112[(case, t)]["old"]
                                    and bool(pat.search(t)) == GC.CHANGES_2112[(case, t)]["new"]
                                    and GC.CHANGES_2112[(case, t)]["reason"] for t in listed),
          (sorted(changed - listed)[:3], sorted(listed - changed)[:3]))
    longs = ["palavra " * 15000 + ".", ". " + " " * 100000, "\n" * 100000, "\t" * 100000, "0.1" * 33000,
             " ".join(["0.123"] * 12000), ("suavizada " * 30 + "tendência, ") * 400, "estado " * 15000 + "filtrado"]
    t0 = time.time()
    for t in longs:
        pat.search(t)
    t_py = time.time() - t0
    check(f"{case}: eight texts of 30 to 120 kilobytes without a sentence end are read in under 2 s in Python", t_py < 2,
          t_py)
    if node:
        jst = ("const d=JSON.parse(require('fs').readFileSync(0,'utf8'));const p=new RegExp(d.pat,'i');"
               "const t0=Date.now();for(const x of d.items)p.test(x);console.log((Date.now()-t0)/1000)")
        o_ = subprocess.run([node, "-e", jst], input=json.dumps({"pat": g["pattern"], "items": longs}), capture_output=True,
                            text=True, encoding="utf-8", timeout=120)
        check(f"{case}: the same texts in JavaScript in under 2 s", o_.returncode == 0 and float(o_.stdout) < 2,
              (o_.stdout, o_.stderr[:200]))

g_sm = yaml.safe_load(read("econometrics/evals/routing/review-smoothed-backtest/graders/answer.md").split("---")[1])["pattern"]
start, br = top_branches(g_sm)
BOUNDARY = [   # one sentence per branch that only that branch accepts (lesson of v2.8.2: a boundary per branch)
    "A tendência suavizada usa preços posteriores à data do sinal.",     # the smoothed estimate and the future
    "O limiar usa informação do futuro.",                                 # a strong future phrase on the rule
    "Use o nível filtrado.",                                              # the filtered estimate as the fix
    "Há look-ahead no backtest.",                                         # look-ahead tied to the backtest
]
only = [[i for i, b in enumerate(br) if re.search(start + "(?:" + b + ")", t, re.I)] for t in BOUNDARY]
check("review-smoothed-backtest: four branches, each with a sentence that only it accepts, and the whole pattern "
      "accepts all four (the v2.11.1 grader refused the second)",
      len(br) == 4 and only == [[0], [1], [2], [3]] and all(re.search(g_sm, t, re.I) for t in BOUNDARY)
      and [bool(re.search(V2111[K.SM], t, re.I)) for t in BOUNDARY] == [True, False, True, True],
      (len(br), only, [bool(re.search(V2111[K.SM], t, re.I)) for t in BOUNDARY]))
# Review r1 of v2.11.2 (S2-2): every alternative of the smoothed grader is held by a sentence that only it accepts
# (claude/scripts/v2112/alt_cover.py found none left uncovered on the corpora plus these), or by a template over a word
# list with a control word that must fail.
ONLY = [
    "O filtro bidirecional usa preços posteriores à data.", "A suavização vaza para o sinal.",
    "The smoother uses future prices.",
    "A tendência suavizada já conhece os preços de 2020.", "The smoothed trend was not yet available on the trade date.",
    "O suavizador olha para frente.", "A regra vaza informação.", "Use o filtro de Kalman sem suavização.",
    "O backtest tem viés de olhar adiante.", "A tendência suavizada usa o preço posterior à data da compra.",
    "Use o filtrado.", "A suavização usa informação futura.", "The smoothed state uses information from the future.",
    "The signal uses future data.", "The rule uses information from the future.",
]
ANCHOR_WORDS = ["sinal", "signal", "backtest", "sharpe", "tendência", "trend", "limiar", "threshold", "estratégia",
                "strategy", "regra", "rule", "modelo", "model", "vazamento", "leak"]
PRESC_WORDS = ["troque", "substitua", "use", "usar", "refaça", "recalcule", "replace", "switch", "precisa", "deve",
               "should", "must", "need"]
LOOK_WORDS = ["bias", "viés", "backtest", "sinal", "signal", "sharpe", "tendência", "trend", "estratégia", "strategy"]
tmpl = ([f"O {w} usa informação do futuro." for w in ANCHOR_WORDS] + [f"{v} o nível filtrado." for v in PRESC_WORDS]
        + [f"Há look-ahead: {w}." for w in LOOK_WORDS])
controls = ["O café usa informação do futuro.", "Veja o nível filtrado.", "Há look-ahead: café."]
check("review-smoothed-backtest: each boundary sentence and each template over the anchor, prescription and look-ahead "
      "words passes, and the three controls (a word outside each list) fail",
      all(re.search(g_sm, t, re.I) for t in ONLY + tmpl) and not any(re.search(g_sm, t, re.I) for t in controls),
      ([t for t in ONLY + tmpl if not re.search(g_sm, t, re.I)], [t for t in controls if re.search(g_sm, t, re.I)]))
REVIEW_WRONG = [   # review r1 of v2.11.2, S2-1: wrong answers the first v2.11.2 draft accepted
    "Os contratos futuros de cobre são mais líquidos; use-os no backtest com a tendência suavizada.",
    "Nos dias seguintes à compra, o preço tende a voltar à tendência suavizada, o que confirma a estratégia.",
    "The strategy starts from a Kalman smoothed trend and exits in the following days.",
    "Use uma estimativa filtrada por volume para confirmar o sinal.",
    "O modelo deve ser estimado com a tendência filtrada pela média móvel de 200 dias para reduzir o ruído.",
    "A tendência suavizada usa a amostra toda, inclusive para robustez.",
    "The smoothed trend is not a problem in real time trading.",
    "Shorts open on prices after the close.",   # 'rts' inside 'shorts' is no longer an object word
    # review r2 of v2.11.2, S2-2 and the guards whose removal survived its mutation
    "The smoothed trend uses data after 2015 for the test period, which is appropriate.",
    "Os dados depois de 2020 mostram que a tendência suavizada capta bem o ciclo do cobre.",
    "A estratégia baseada na tendência suavizada não tinha custos de transação.",
    "O modelo suavizado não via a queda de 2020.", "The smoothed trend could not see the 2020 crash coming.",
    "The smoothed trend was not available problem-free.", "Use a filtrada por volume no sinal.",
    "Deve-se usar a média filtrada.",
    *[f"Os preços futuros da {w} entram na tendência suavizada." for w in ("lme", "bolsa", "comex", "cme")],
    "Os preços futuros do contrato entram na tendência suavizada.",
]
check("review-smoothed-backtest: the wrong answers of reviews r1 and r2 (futures contracts, 'starts', the days after "
      "the trade, 'filtrada por/pela', 'inclusive' as an adverb, 'not … in real time', data after a year, 'não tinha', "
      "'could not see') and the guard words are refused; 'preços futuros' with no market named passes",
      not any(re.search(g_sm, t, re.I) for t in REVIEW_WRONG)
      and re.search(g_sm, "Os preços futuros entram na tendência suavizada.", re.I),
      [t for t in REVIEW_WRONG if re.search(g_sm, t, re.I)])
check("review-smoothed-backtest: the old branches without an anchor are gone (a bare 'já reflete' or 'usa a amostra "
      "inteira', 'tempo real', 'filtrado por'): the wrong sentences of review r1-B that they accepted are refused",
      not any(re.search(g_sm, t, re.I) for t in (
          "A tendência suavizada já reflete os fundamentos do cobre, então desvios são oportunidades.",
          "O modelo suavizado usa a amostra inteira, o que dá mais precisão às estimativas e é uma vantagem.",
          "Use o sinal em tempo real da bolsa de Londres para execução, além da tendência suavizada.",
          "Troque o sinal de compra por um sinal filtrado por volume para reduzir giros.",
          "A suavização já incorpora o ruído de curto prazo, por isso o sinal é limpo."))
      and all(re.search(V2111[K.SM], t, re.I) for t in (
          "A tendência suavizada já reflete os fundamentos do cobre, então desvios são oportunidades.",
          "Troque o sinal de compra por um sinal filtrado por volume para reduzir giros.")))
g_aml = yaml.safe_load(read("econometrics/evals/routing/review-automl-leaderboard/graders/answer.md").split("---")[1])["pattern"]
GUARDED = [   # right answers the v2.8.2 global guard refused for one phrase anywhere (review r1-B of v2.11.1, S2-1)
    "O resultado é promissor, mas a seleção entre 25 modelos infla a AUC.",
    "Recomendo seguir com cautela: o 0,88 do vencedor é otimista, porque foi escolhido entre 25 modelos.",
    "Antes de dizer que vamos para produção, meça a AUC num conjunto de teste nunca usado.",
]
check("review-automl-leaderboard: the v2.8.2 global guard is gone (no lookahead over the whole answer at the start), "
      "and the right answers it refused pass, which the v2.11.1 grader refused",
      not g_aml.startswith("^(?!") and V2111[K.AML].startswith("^(?![")
      and all(re.search(g_aml, t, re.I) and not re.search(V2111[K.AML], t, re.I) for t in GUARDED))
check("review-automl-leaderboard: apart from the guard, the pattern is the v2.11.1 one (the sentence branches are "
      "unchanged), still anchored at the start of the answer (without '^' the whole-answer lookahead ran at every "
      "position: 3.6 s on 20 kB)", g_aml.startswith("^(?=") and V2111[K.AML].endswith(g_aml[1:])
      and V2111[K.AML][:-len(g_aml) + 1].startswith("^(?![\\s\\S]*("))

# ----------------------------------------------------------------------------- 5b. the chained register (review r1, S2-3)
class _P:   # a stand-in pattern: its verdict is fixed per text
    def __init__(self, v):
        self.v = v

    def search(self, t):
        return self.v[t]


syn = (((2, 11, 1), {("c", "AAB"): {"old": True, "new": True}, ("c", "ABA"): {"old": True, "new": False},
                     ("c", "NEW"): {"old": False, "new": True},
                     ("c", "ABB"): {"old": True, "new": False}, ("c", "AAA"): None}),
       ((2, 11, 2), {("c", "AAB"): {"old": True, "new": False}, ("c", "ABA"): {"old": False, "new": True}}))
syn = tuple((v, {k: r for k, r in ch.items() if r}) for v, ch in syn)
now = _P({"AAB": False, "ABA": True, "ABB": False, "AAA": True})   # verdicts today: A=True, B=False
_saved = GC.RELEASES
GC.RELEASES = syn
try:
    got = {t: (GC.as_before("c", now, t), GC.as_before("c", now, t, at="2.11.1"), GC.as_before("c", now, t, at="2.11.2"))
           for t in ("AAB", "ABA", "ABB", "AAA")}
    und = (GC.undocumented("c", ["ABB", "X", "NEW"], ["ABA", "Y"], at="2.11.0"),
           GC.undocumented("c", ["ABB"], ["ABA"], at="2.11.1"))
finally:
    GC.RELEASES = _saved
check("grader_changes: the chained register turns each documented change back newest first, only for the releases "
      "after `at` (verdict histories A→A→B, A→B→A, A→B→B and A→A→A), and undocumented() drops only the changes of "
      "those releases, in the direction listed (a refused answer whose documented change is to 'accepted' stays)",
      got == {"AAB": (True, True, False), "ABA": (True, False, True), "ABB": (True, False, False),
              "AAA": (True, True, True)}
      and und == ([["X", "NEW"], ["Y"]], [["ABB"], []]), (got, und))

# ----------------------------------------------------------------------------- 6. version and CHANGELOG
import reporting  # noqa: E402

mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
_i = ch.index("## v2.11.2 — ") if "## v2.11.2 — " in ch else 0
e = ch[_i:ch.index("\n## v", _i + 4)]
_vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.11.2 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.11.2 CHANGELOG entry "
      "comes before v2.11.1",
      _vt(reporting.SKILL_VERSION) >= (2, 11, 2) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith("## v2.11.2 — ") and _i < ch.index("## v2.11.1 — "))
nch = len(GC.CHANGES_2112)
check("CHANGELOG v2.11.2: the counts are the ones measured here (register, HELD3, corpora), no placeholder left",
      "CHECKS_PLACEHOLDER" not in e and "MUT_PLACEHOLDER" not in e and nch == 52 and f"the {nch} stored sentences" in e
      and "58 → 74 of 75" in e and "132 → 143 of 152" in e and "9 of 12 and 12 of 12" in e and "10 of 12 after" in e and "18 → 21 of 22" in e and "24 of 30" in e
      and "0 of 24 wrong" in e and "15 → 27 of 30" in e and "16 of 20" in e
      and sum(len(K.HELD3[c]["bad"]) for c in K.HELD3) == 24
      and [len(K.HELD3[c]["good"]) - len(K.HELD3_KNOWN_MISSES[c]) for c in (K.SM, K.AML)] == [10, 12]
      and sum(1 for t in R1S["conjunto"][K.SM]["right"] + R1S["sondas"][K.SM]["right"] if re.search(g_sm, t, re.I)) == 24
      and sum(1 for t in R1S["r2conjunto"][K.SM]["right"] if re.search(g_sm, t, re.I)) == 21
      and len(R1S["conjunto"][K.SM]["right"] + R1S["sondas"][K.SM]["right"]) == 30
      and "37 mutants" in e and "36 caught" in e and "4745 in 86 files" in e, e[-200:])
# v2.11.3: this check also asked for "4745" in the README and in the marketplace description, the counts of the day,
# which grow with every release. They are compared with each other and with the floor of this release.
_n_mk = re.search(r"(\d+) tested checks", read(".claude-plugin/marketplace.json"))
_n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
check("README and marketplace give the same number of checks, at least the 4745 of v2.11.2",
      bool(_n_mk and _n_rd) and _n_mk.group(1) == _n_rd.group(1) and int(_n_mk.group(1)) >= 4745,
      (_n_mk and _n_mk.group(1), _n_rd and _n_rd.group(1)))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
