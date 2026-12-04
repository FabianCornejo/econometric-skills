"""v2.11.0: Bayesian updating with conjugate priors (proposal E5a) and teaching (E8). The numbers of the new functions
are tested in tests/test_bayes.py (rule T4: tests by module); this file holds the checks of the release:

- the routing case bayes-conversion-prior and its grader, measured in Python and JavaScript on tests/corpora_v2110.py
  (a tuning set committed with the grader, a held-out set written after it) and against its own prompt;
- SKILL.md and statistics/SKILL.md: only the documented pairs change (tests/skillmd_changes.py), the description of
  SKILL.md is unchanged;
- every number written in the texts (statistics-foundations.md §1 and §15, interpretation-rules.md, CHANGELOG) is the
  one the functions print;
- the rules of v2.11.0, the review checklist, teaching.md §7, version, CHANGELOG and VALIDATION.md rows.
"""
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402

import bayes  # noqa: E402
import corpora_v2110 as C  # noqa: E402
import reporting  # noqa: E402
import simulation  # noqa: E402
import skillmd_changes as SC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. routing case and grader
case = ROOT / "econometrics" / "evals" / "routing" / "bayes-conversion-prior"
g_txt = (case / "graders" / "answer.md").read_text(encoding="utf-8")
m = re.search(r"^pattern: '(.*)'$", g_txt, re.M)
PAT = m.group(1) if m else ""
prompt_md = (case / "prompt.md").read_text(encoding="utf-8")
prompt = prompt_md.split("---", 2)[2]
fired = (case / "graders" / "skill-fired.md").read_text(encoding="utf-8")
check("bayes-conversion-prior: prompt with front matter (description, routing tag, Skill allowed) and the two graders",
      prompt_md.startswith("---\ndescription:") and "routing" in prompt_md.split("---", 2)[1]
      and "Skill" in prompt_md.split("---", 2)[1] and "type: tool_used" in fired and "flags: i" in g_txt)
pat = re.compile(PAT, re.I)
good = C.GOOD + C.HELD_GOOD + C.R1_GOOD + C.HELD2_GOOD + C.R2_GOOD + C.HELD3_GOOD
bad = C.BAD + C.HELD_BAD + C.R1_BAD + C.HELD2_BAD + C.R2_BAD + C.HELD3_BAD
check("bayes-conversion-prior: the grader accepts every right answer of the tuning, held-out and review sets (Python)",
      PAT and all(pat.search(g) for g in good), [g for g in good if not pat.search(g)])
check("bayes-conversion-prior: the grader refuses every wrong answer of the three sets (Python)",
      PAT and not any(pat.search(b) for b in bad), [b for b in bad if pat.search(b)])
check("bayes-conversion-prior: the prompt itself does not satisfy the grader", PAT and not pat.search(prompt))
check("KNOWN_MISSES are missed and KNOWN_FALSE_PASSES pass (presence grader; read by hand in a routing round)",
      not any(pat.search(s) for s in C.KNOWN_MISSES) and all(pat.search(s) for s in C.KNOWN_FALSE_PASSES))
check("corpus sizes after the simplification of review r2: 37 right and 42 wrong answers measured (held-out set 3: 6 and "
      "6), 7 known misses (5 dropped with the fragile branches)", len(good) == 37 and len(bad) == 42 and len(C.KNOWN_MISSES) == 7
      and len(C.SIMPLIFIED_AWAY) == 5, (len(good), len(bad), len(C.KNOWN_MISSES)))
node = shutil.which("node")
if node:
    every = good + bad + C.KNOWN_MISSES + C.KNOWN_FALSE_PASSES + [prompt]
    js = subprocess.run([node, "-e", "const r=new RegExp(process.argv[1],'i');const a=JSON.parse(process.argv[2]);"
                         "console.log(JSON.stringify(a.map(s=>r.test(s))))", PAT, json.dumps(every)],
                        capture_output=True, text=True)
    try:
        jv = json.loads(js.stdout)
    except json.JSONDecodeError:
        jv = None
    check("bayes-conversion-prior: JavaScript gives the same verdicts as Python on every sentence",
          jv == [bool(pat.search(s)) for s in every], js.stderr[:300])
else:
    print("SKIP bayes-conversion-prior: node not found (JavaScript check)")
# the prompt's numbers: 4% worth 50 visits is Beta(2, 48); the grader's Beta(14, 236) is that posterior
r = bayes.beta_binomial(12, 200, prior=(2, 48), threshold=0.05, show=False)
check("the grader's Beta(14, 236) is the posterior of the prompt (12 of 200, Beta(2, 48)), and the corpus's 0.63 and "
      "[3.1%, 8.8%] are its numbers", r["posterior"]["a"] == 14 and r["posterior"]["b"] == 236
      and f"{r['prob_above']:.2f}" == "0.63" and f"{100 * r['ci_low']:.1f}" == "3.1" and f"{100 * r['ci_high']:.1f}" == "8.8",
      (r["prob_above"], r["ci_low"], r["ci_high"]))

# ------------------------------------------------------------------ 2. SKILL.md and statistics/SKILL.md
SKILL_V2101 = "503b3225a1e4ed1dbc76440ba3832b00798dfbbabde8c3229ef1e96c0ac2627c"   # git show cb405bf:econometrics/SKILL.md
STAT_V2101 = "a7a0063bc1a5e8bc2f77911b2b6b43524eff81f082487d1dfef719cf933f92a0"    # .../statistics/SKILL.md
skill = read("econometrics/SKILL.md")
undone, bad_pairs = SC.undo_since(skill, "SKILL.md", "2.10.1")
check("SKILL.md minus the two documented v2.11.0 rows is the v2.10.1 file (nothing else changed)",
      not bad_pairs and hashlib.sha256(undone.encode("utf-8")).hexdigest() == SKILL_V2101, bad_pairs)
desc = lambda t: re.search(r'^description: "(.*)"$', t, re.M).group(1)  # noqa: E731
check("the description of SKILL.md is unchanged", desc(skill) == desc(undone))
stat = read("econometrics/statistics/SKILL.md")
s_undone, s_bad = SC.undo_since(stat, "statistics/SKILL.md", "2.10.1")
check("statistics/SKILL.md minus its two documented v2.11.0 changes is the v2.10.1 file",
      not s_bad and hashlib.sha256(s_undone.encode("utf-8")).hexdigest() == STAT_V2101, s_bad)
check("the registry holds the v2.11.0 pairs for both files",
      ("2.11.0", SC.V2110) in SC.CHANGES["SKILL.md"] and ("2.11.0", SC.STAT_V2110) in SC.CHANGES["statistics/SKILL.md"])
check("the routing row names bayes.beta_binomial and normal_mean, §15 exists, and the functions exist",
      "`bayes.beta_binomial`, `normal_mean`" in skill and "`statistics-foundations.md` §15" in skill
      and re.search(r"^## 15\. ", read("econometrics/references/statistics-foundations.md"), re.M)
      and callable(bayes.beta_binomial) and callable(bayes.normal_mean))
check("statistics/SKILL.md description stays within 1024 characters", len(desc(stat)) <= 1024, len(desc(stat)))

# ------------------------------------------------------------------ 3. numbers written in the texts
sf = read("econometrics/references/statistics-foundations.md")
r = bayes.beta_binomial(12, 200, prior=[(2, 48), "uniform"], threshold=0.05, show=False)
tab = r["table"]
# review r1-B S3-1: the example uses the prompt's prior (a guess of 4% worth 50 visits = Beta(0.04 x 50, 0.96 x 50))
check("§15 example: Beta(2, 48) is 4% worth 50 visits; posterior Beta(14, 236), mean 0.0560, interval [0.0311, 0.0876], "
      "P 0.63, and 0.79 with a uniform prior are the function's numbers",
      (0.04 * 50, 0.96 * 50) == (2.0, 48.0) and "Beta(m·w, (1 − m)·w)" in sf and "Beta(2, 48)" in sf
      and r["posterior"]["a"] == 14 and r["posterior"]["b"] == 236 and f"{r['estimate']:.4f}" == "0.0560"
      and f"{r['ci_low']:.4f}" == "0.0311" and f"{r['ci_high']:.4f}" == "0.0876"
      and f"{tab.loc['Beta(2, 48)', 'prob_above']:.2f}" == "0.63" and f"{tab.loc['uniform', 'prob_above']:.2f}" == "0.79"
      and all(s in sf for s in ["mean 0.0560", "[0.0311, 0.0876]", "= 0.63", "uniform prior, 0.79"]))
# Warner example, computed here by simulation of the design (not by the text's formula)
rng = np.random.default_rng(1965)
p_, n_, pi_ = 0.7, 1000, 0.25
lam = pi_ * p_ + (1 - pi_) * (1 - p_)
yes = rng.binomial(n_, lam, 400000) / n_
est = (p_ - 1) / (2 * p_ - 1) + yes / (2 * p_ - 1)
se_sim = est.std()
check("§1 Warner example: 40% yes with p = 0.7 gives pi = 0.25 (lambda = 0.40) and SE 0.0387 (simulated), 2.8 times "
      "the direct SE 0.0137", abs(lam - 0.40) < 1e-12 and abs(se_sim - 0.0387) < 0.0004
      and abs(math.sqrt(0.25 * 0.75 / 1000) - 0.0137) < 0.00005 and abs(se_sim / 0.0137 - 2.8) < 0.05
      and all(s in sf for s in ["π̂ = 0.25 with SE 0.0387", "2.8 times", "(0.0137)"]), se_sim)
check("§12 and §1: the n² trap is named in both places",
      sf.count("n²") >= 2 and "understates the variance n-fold" in sf and "understates it n-fold" in sf)
dc = simulation.demo_credible_coverage()
ir = read("econometrics/references/interpretation-rules.md")
check("interpretation-rules v2.11.0: the 0.10 at theta = 0.5 with Beta(8, 32) and n = 30 is the demo's number",
      f"{dc['table'].loc[0.5, 'informative Beta(8, 32)']:.2f}" == "0.10" and "0.10 at theta = 0.5" in ir)
ch = read("CHANGELOG.md")
t_ = dc["table"]
check("CHANGELOG: the demo numbers (0.930 to 0.974 from 0.05 to 0.8, 0.788 at 0.0079, 0 at 0.0005, Wilson 0.977 and "
      "0.985, 0.998 at 0.2, 0.100 at 0.5, average 0.950) are the demo's",
      f"{t_.loc[0.05:, 'flat Beta(1, 1)'].min():.3f}" == "0.930" and f"{t_.loc[0.05:, 'flat Beta(1, 1)'].max():.3f}" == "0.974"
      and f"{t_.loc[0.0079, 'flat Beta(1, 1)']:.3f}" == "0.788" and t_.loc[0.0005, "flat Beta(1, 1)"] == 0
      and f"{t_.loc[0.0079, 'Wilson']:.3f}" == "0.977" and f"{t_.loc[0.0005, 'Wilson']:.3f}" == "0.985"
      and all(s in ch for s in ["0.788 at 0.0079", "0 at 0.0005", "Wilson 0.977 and 0.985"])
      and f"{t_.loc[0.2, 'informative Beta(8, 32)']:.3f}" == "0.998"
      and f"{t_.loc[0.5, 'informative Beta(8, 32)']:.3f}" == "0.100"
      and all(f"{v:.3f}" == "0.950" for v in dc["average_under_prior"].values())
      and all(s in ch for s in ["0.930 to 0.974", "0.998 at 0.2", "0.100 at 0.5", "average 0.950"]))

# review r1-B S2-3: the flat prior's coverage near 0 (statistics-foundations.md §15), on a fine grid computed here
from scipy import stats as _st  # noqa: E402


def _flat_cov(n, th):
    ks = np.arange(n + 1)
    lo, hi = _st.beta.ppf(0.025, 1 + ks, 1 + n - ks), _st.beta.ppf(0.975, 1 + ks, 1 + n - ks)
    th = np.asarray(th)[:, None]
    return (_st.binom.pmf(ks[None, :], n, th) * ((lo[None, :] <= th) & (th <= hi[None, :]))).sum(1), lo[0]


mid, _ = _flat_cov(30, np.linspace(0.05, 0.5, 20001))
dips = {}
for n_ in (30, 200):
    cov_, lo0 = _flat_cov(n_, np.linspace(1e-6, 0.05, 40001))
    th_ = np.linspace(1e-6, 0.05, 40001)
    above = th_ > lo0
    i_ = np.argmin(np.where(above, cov_, 2))
    lo1 = float(_st.beta.ppf(0.025, 2, n_))                      # lower end of the interval after one success
    back = float(_flat_cov(n_, [lo1 * (1 + 1e-9)])[0][0])
    dips[n_] = (float(cov_[i_]), float(n_ * th_[i_]), float(lo0), float(cov_[~above].max()), back)
check("§15: flat prior 0.92 to 0.98 for theta in [0.05, 0.5] at n = 30; as low as 0.79 just below n theta about 0.24 "
      "and about 0.98 just above (n = 30 and 200); 0 below the lower end with k = 0, which is about 0.025/(n + 1)",
      f"{mid.min():.2f}" == "0.92" and f"{mid.max():.2f}" == "0.98"
      and all(f"{d[0]:.2f}" == "0.79" and abs(d[1] - 0.24) < 0.01 and abs(d[2] / (0.025 / (nn + 1)) - 1) < 0.02
              and d[3] == 0 and f"{d[4]:.2f}" == "0.98" for nn, d in dips.items())
      and all(s in sf for s in ["0.92 to 0.98 for theta between 0.05 and 0.5", "as low as 0.79 just below n·theta ≈ 0.24",
                                "about 0.025/(n + 1)"]), (mid.min(), mid.max(), dips))

# ------------------------------------------------------------------ 4. rules, checklist, teaching
sec = ir[ir.index("## Rules added in v2.11.0"):]
check("interpretation-rules.md has the four v2.11.0 rules",
      all(s in sec for s in ["Say which kind of interval it is", "A posterior probability is not a p-value",
                             "states its prior, its weight and its sensitivity",
                             "assumes observations independent given the parameter"]))
rc = read("econometrics/references/review-checklist.md")
check("review checklist: the Bayesian reporting item names the functions and the rules",
      "Bayesian reporting" in rc and "`bayes.beta_binomial`" in rc and "v2.11.0" in rc)
te = read("econometrics/references/teaching.md")
s7 = te[te.index("## 7. Lessons on probability, Bayes and dynamics"):]
check("teaching.md §7 covers the six lessons of E8",
      all(s in s7 for s in ["LLN and CLT with the delta method", "Multivariate normal", "Two meanings of probability",
                            "Finite Markov chains", "Kalman filter as Bayesian updating", "Randomized response"]))
check("teaching.md: the demo is in the list of ready-made demos and in the table of simulations",
      "`demo_credible_coverage` (two meanings of probability)" in te and "| Two meanings of probability |" in te)

# ------------------------------------------------------------------ 5. version, CHANGELOG, VALIDATION
mk = json.loads(read(".claude-plugin/marketplace.json"))
vers = {p_["version"] for p_ in mk["plugins"]}
_ver = tuple(int(x) for x in reporting.SKILL_VERSION.split("."))   # v2.11.1: open to later releases (lesson v2.6.8)
check("version 2.11.0 or later in marketplace, SKILL_VERSION and the top of the CHANGELOG (all equal), and a v2.11.0 entry",
      vers == {reporting.SKILL_VERSION} and _ver >= (2, 11, 0)
      and re.search(r"^## (v[\d.]+)", ch, re.M).group(1) == "v" + reporting.SKILL_VERSION
      and re.search(r"^## v2\.11\.0 — ", ch, re.M) is not None)
check("CHANGELOG v2.11.0 has its checks count (no placeholder left)", "CHECKS_TOTAL" not in ch)
va = read("VALIDATION.md")
check("VALIDATION.md has rows for bayes.beta_binomial, bayes.normal_mean and simulation.demo_credible_coverage",
      all(f"| `{f}` |" in va for f in ["bayes.beta_binomial", "bayes.normal_mean", "simulation.demo_credible_coverage"]))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
