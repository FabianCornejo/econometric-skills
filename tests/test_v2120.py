"""v2.12.0: version, CHANGELOG, SKILL.md, the two routing cases and the texts that state this release's rules.

The functions of this release (estimation.emm, estimation.indirect_inference, the Parzen kernel) are tested in
tests/test_estimation_simulated.py. Here: the version in its three places, the CHANGELOG entry and its counts,
SKILL.md (only the two documented pairs changed; the description and section 4 are those of v2.11.3), the two
routing cases and their graders in Python and JavaScript, that the constants the texts quote are the ones in the
code, and that the keys the docstrings promise are the keys returned.

Run from the repository root:  python3 tests/test_v2120.py
"""
import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402

import corpora_v2120 as C  # noqa: E402
import estimation  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


# ------------------------------------------------------------------ 1. version, CHANGELOG, counts
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.12.0 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)]
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.0 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.0 CHANGELOG entry "
      "comes before v2.11.3",
      vt(reporting.SKILL_VERSION) >= (2, 12, 0) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.11.3 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("no placeholder left in the entry, the README or the marketplace; the entry gives its count of checks and files",
      "PLACEHOLDER" not in e + read("README.md") + read(".claude-plugin/marketplace.json") and bool(n_ch), e[-300:])
check("README and marketplace give the same number of checks, at least the one this entry states",
      bool(n_mk and n_rd and n_ch) and n_mk.group(1) == n_rd.group(1) and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5012,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.group(1)))
check("the entry names the two new test files, each exists, and its file count is not above the number of test files",
      "`test_estimation_simulated.py`" in e and "`test_v2120.py`" in e
      and (ROOT / "tests" / "test_estimation_simulated.py").exists() and bool(n_ch)
      and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)), n_ch and n_ch.group(2))
check("README and marketplace name the new capability",
      "estimation by simulation" in read("README.md") and "estimation by simulation" in mk["description"])

# ------------------------------------------------------------------ 2. SKILL.md
SKILL_V2113 = "a585ffe87f69d597d11cb8ffbd1a92e24a507cb5689fe699d96c0bf54616fbfc"   # git show 14132d4:econometrics/SKILL.md
SEC4_V2113 = "dd0a5bade26bc6b7ab81d291c0bc8ad6840b1076995c5332d8d78d5a79e0c17c"    # its section 4, heading to heading
skill = read("econometrics/SKILL.md")
undone, bad_pairs = SC.undo_since(skill, "SKILL.md", "2.11.3")
check("SKILL.md minus the two documented v2.12.0 pairs (a routing row, the text of estimation.py) is the v2.11.3 file",
      not bad_pairs and hashlib.sha256(undone.encode("utf-8")).hexdigest() == SKILL_V2113
      and ("2.12.0", SC.V2120) in SC.CHANGES["SKILL.md"], bad_pairs)
desc = lambda t: re.search(r'^description: "(.*)"$', t, re.M).group(1)  # noqa: E731
check("the description of SKILL.md is unchanged and within 1024 characters", desc(skill) == desc(undone) and len(desc(skill)) <= 1024)
# v2.12.9 changed section 4 (a documented pair): the text at v2.12.0 is the file with the later releases undone
at_2120, bad_2120 = SC.undo_since(skill, "SKILL.md", "2.12.0")
sec4 = at_2120[at_2120.index("## 4. Non-negotiable rules"):at_2120.index("## 5. Output contract")]
check("section 4 (non-negotiable rules) of v2.12.0 is the v2.11.3 text, character by character",
      not bad_2120 and hashlib.sha256(sec4.encode("utf-8")).hexdigest() == SEC4_V2113, bad_2120)
row = next((ln for ln in skill.splitlines() if "`estimation.emm`, `indirect_inference`" in ln), "")
check("the new routing row points to estimation-theory.md section 9, names both functions, says 'no likelihood' and "
      "warns against simulated moments through estimation.gmm; the sequential row still follows the GMM row",
      "`estimation-theory.md` §9" in row and "no likelihood" in row and "never simulated moments through `estimation.gmm`" in row
      and skill.index(SC.ROW_GMM) + len(SC.ROW_GMM) == skill.index(SC.ROW_SEQ), row)

# ------------------------------------------------------------------ 3. the routing cases and their graders
node = shutil.which("node")
for case, key, k, sizes in (("emm-stochastic-volatility", "EMM", "emm", (18, 18, 2, 2)),
                            ("review-simulated-moments-se", "REV", "rev", (15, 18, 3, 2))):
    d = ROOT / "econometrics" / "evals" / "routing" / case
    g_txt = (d / "graders" / "answer.md").read_text(encoding="utf-8")
    m = re.search(r"^pattern: '(.*)'$", g_txt, re.M)
    PAT = m.group(1) if m else ""
    prompt_md = (d / "prompt.md").read_text(encoding="utf-8")
    prompt = prompt_md.split("---", 2)[2]
    fired = (d / "graders" / "skill-fired.md").read_text(encoding="utf-8")
    check(f"{case}: prompt with front matter (description, routing tag, Skill allowed) and the two graders",
          prompt_md.startswith("---\ndescription:") and "routing" in prompt_md.split("---", 2)[1]
          and "Skill" in prompt_md.split("---", 2)[1] and "type: tool_used" in fired and "flags: i" in g_txt
          and "target: last_message" in g_txt)
    pat = re.compile(PAT, re.I)
    good = getattr(C, key + "_GOOD") + getattr(C, key + "_HELD_GOOD")
    bad = getattr(C, key + "_BAD") + getattr(C, key + "_HELD_BAD")
    check(f"{case}: the grader accepts every right answer of the tuning and held-out sets (Python)",
          PAT and all(pat.search(s) for s in good), [s for s in good if not pat.search(s)])
    check(f"{case}: the grader refuses every wrong answer of the two sets (Python)",
          PAT and not any(pat.search(s) for s in bad), [s for s in bad if pat.search(s)])
    check(f"{case}: the prompt itself does not satisfy the grader", PAT and not pat.search(prompt))
    check(f"{case}: KNOWN_MISSES are missed and KNOWN_FALSE_PASSES pass (a presence grader; read by hand in a routing round)",
          not any(pat.search(s) for s in C.KNOWN_MISSES[k]) and all(pat.search(s) for s in C.KNOWN_FALSE_PASSES[k]))
    check(f"{case}: corpus sizes (right, wrong, known misses, known false passes) = {sizes}",
          (len(good), len(bad), len(C.KNOWN_MISSES[k]), len(C.KNOWN_FALSE_PASSES[k])) == sizes,
          (len(good), len(bad), len(C.KNOWN_MISSES[k]), len(C.KNOWN_FALSE_PASSES[k])))
    tg, tb = getattr(C, key + "_R1B_GOOD"), getattr(C, key + "_R1B_BAD")
    miss = [i for i, s in enumerate(tg) if not pat.search(s)]
    fpass = [i for i, s in enumerate(tb) if pat.search(s)]
    check(f"{case}: on the 30 sentences the reviewer wrote without seeing the grader, the misses and the false "
          "passes are exactly the recorded ones (emm: 0 and 7; review: 2 and 7), and every false pass is a negation "
          "or a dismissal, which a presence grader does not read",
          len(tg) == len(tb) == 15 and miss == C.R1B_MISSES[k] and fpass == C.R1B_FALSE_PASSES[k]
          and (len(miss), len(fpass)) == ((0, 7) if k == "emm" else (2, 7)), (miss, fpass))
    sg, sb = getattr(C, key + "_R2_GOOD"), getattr(C, key + "_R2_BAD")
    miss2 = [i for i, s in enumerate(sg) if not pat.search(s)]
    fpass2 = [i for i, s in enumerate(sb) if pat.search(s)]
    check(f"{case}: on the sentences of the second reviewer (not adversarial) the misses are the recorded ones "
          "(emm: 2 of 8; review: none of 10) and no wrong answer passes (0 of 8 and 0 of 12)",
          miss2 == C.R2_MISSES[k] and fpass2 == C.R2_FALSE_PASSES[k] == []
          and (len(sg), len(sb), len(miss2)) == ((8, 8, 2) if k == "emm" else (10, 12, 0)), (miss2, fpass2))
    check(f"{case}: no alternative of the pattern is empty (an empty one matches everything)",
          "||" not in PAT and "(|" not in PAT and "|)" not in PAT and "(?:|" not in PAT and not PAT.startswith("|")
          and not PAT.endswith("|") and not pat.search(""))
    if node:
        every = good + bad + C.KNOWN_MISSES[k] + C.KNOWN_FALSE_PASSES[k] + tg + tb + sg + sb + C.R1B_PYJS + [prompt, "x " * 60000]
        # the sentences go through stdin: a 120 kB argument is over the command-line limit of Windows (WinError 206)
        js = subprocess.run([node, "-e", "const r=new RegExp(process.argv[1],'i');const a=JSON.parse(require('fs')"
                             ".readFileSync(0,'utf8'));console.log(JSON.stringify(a.map(s=>r.test(s))))", PAT],
                            input=json.dumps(every), capture_output=True, text=True, timeout=60, encoding="utf-8")
        try:
            jv = json.loads(js.stdout)
        except json.JSONDecodeError:
            jv = None
        check(f"{case}: JavaScript gives the same verdicts as Python on every sentence, and a 120 kB text is read in "
              "time", jv == [bool(pat.search(s)) for s in every], js.stderr[:300])
    else:
        print(f"SKIP {case}: node not found (JavaScript check)")
check("the review case's prompt has the two errors and no word that names them (standard error, fixed shocks)",
      "sorteando os choques de novo a cada avaliação" in read("econometrics/evals/routing/review-simulated-moments-se/prompt.md")
      and "50.000" in read("econometrics/evals/routing/review-simulated-moments-se/prompt.md")
      and not re.search(r"erro-padr|n[uú]meros aleat[oó]rios comuns|choques fixos",
                        read("econometrics/evals/routing/review-simulated-moments-se/prompt.md").split("---", 2)[2]))

# ------------------------------------------------------------------ 4. constants and texts
theory = read("econometrics/references/estimation-theory.md")
rules = read("econometrics/references/interpretation-rules.md")
doc_e = " ".join(estimation.emm.__doc__.split())
doc_i = " ".join(estimation.indirect_inference.__doc__.split())
check("the limits quoted are the constants in the code: 0.05 SE (mean data score), 1.25 and 3 standard deviations "
      "(wide-band variance over the one used), 0.1 (n/N notice), 1000 simulated rows (short simulation), 60 sets "
      "and 20 per statistic (cov_shocks), in the docstrings, estimation-theory.md section 9 and the entry",
      (estimation.EMM_SCORE_TOL, estimation.EMM_HAC_RATIO, estimation.SIM_NOTICE, estimation.HAC_BAND_Z,
       estimation.SIM_SHORT_N, estimation.COV_SHOCKS_FEW, estimation.COV_SHOCKS_PER_STAT) == (0.05, 1.25, 0.1, 3.0, 1000, 60, 20)
      and "within 0.05 of its standard error" in doc_e and "within 0.05 of its standard error" in theory
      and "above 25% and above 3 standard deviations" in theory and "above n/N = 0.1" in theory
      and "under 1000 rows" in theory and "N under 1000 rows" in doc_e
      and "the larger of 60 and 20 per statistic" in theory and "the larger of 60 and 20 per statistic" in doc_i
      and "0.05" in e and "1.25 times and above 3 standard deviations" in e and "under 1000 rows" in e
      and "the larger of 60 sets and 20 per statistic" in e and "the larger of 60 sets and 20 per statistic" in rules)
sec9 = theory[theory.index("## 9. Estimation by simulation"):] if "## 9. Estimation by simulation" in theory else ""
check("estimation-theory.md section 9: when to use it, fixed shocks, both functions with an example each, the factor "
      "1 + n/N attributed to Duffie and Singleton, identification, the small-sample limit, the lecture's commit",
      all(s in sec9 for s in ("With a likelihood, use `mle`", "common random numbers", "est.emm(", "est.indirect_inference(",
                              "Duffie and Singleton (1993)", "necessary, not sufficient", "1.20 with N = n = 200", "cc3b856",
                              "Gallant and Tauchen assume N large enough")), sec9[:200])
_i12 = rules.index("## Rules added in v2.12.0") if "## Rules added in v2.12.0" in rules else -1
r12 = rules[_i12:rules.find("\n## ", _i12 + 4) if rules.find("\n## ", _i12 + 4) > 0 else len(rules)] if _i12 >= 0 else ""  # v2.12.1: up to the next section
check("interpretation-rules.md, v2.12.0: seven rules (likelihood first, never gmm on simulated moments, fixed shocks, "
      "the auxiliary model is a lens, J, order condition, small samples)",
      r12.count("\n- **") == 7 and "Never pass simulated moments to `estimation.gmm`" in r12
      and "about a fifth of the right ones" in r12 and "never evidence that the structural model is right" in r12, r12[:200])
bib = read("econometrics/references/bibliography.md")
check("bibliography: Gallant and Tauchen (1996), Gouriéroux, Monfort and Renault (1993), Smith (1993), Duffie and "
      "Singleton (1993)", all(s in bib for s in ("Gallant and Tauchen (1996)", "Gouriéroux, Monfort and Renault (1993)",
                                                  "Smith (1993)", "Duffie and Singleton (1993)")))
check("the module docstring of estimation.py lists gmm, lr_test, emm and indirect_inference",
      all(s in estimation.__doc__ for s in ("gmm(moments, theta0", "lr_test(", "emm(simulate, shocks", "indirect_inference(simulate")))


# ------------------------------------------------------------------ 5. the keys the docstrings promise
def doc_keys(doc):
    block = doc[doc.index("Returns a dict"):]
    block = block[:block.index("\n\n")]
    lines = block.splitlines()[1:]
    ind = len(lines[0]) - len(lines[0].lstrip())     # Python 3.13 strips the common indentation of a docstring
    keys = []
    for ln in lines:
        if len(ln) - len(ln.lstrip()) == ind and ln.lstrip().startswith('"'):
            keys += re.findall(r'"(\w+)"', ln.strip().split("  ")[0])
    return keys


def quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **kw)


rng = np.random.default_rng(1)
y = rng.standard_normal(400) * 2.0 + 1.0
sim = lambda r, e: r[0] + r[1] * e                                              # noqa: E731
ll = lambda th, d: -0.5 * np.log(2 * np.pi) - np.log(th[1]) - 0.5 * (d - th[0]) ** 2 / th[1] ** 2   # noqa: E731
fe = quiet(estimation.emm, sim, rng.standard_normal(8000), y, ll, [0.5, 1.5], theta0=[0.5, 1.5], bounds=[None, (1e-6, None)])
stat = lambda d: np.array([d.mean(), d.std(), np.mean(np.abs(d - d.mean()))])    # noqa: E731
fi = quiet(estimation.indirect_inference, sim, [rng.standard_normal(400) for _ in range(10)], y, stat, [0.5, 1.5],
           cov_shocks=[rng.standard_normal(400) for _ in range(60)], bounds=[None, (1e-6, None)])
check("emm returns exactly the keys of its docstring's Returns block, in that order; so does indirect_inference",
      list(fe) == doc_keys(estimation.emm.__doc__) and list(fi) == doc_keys(estimation.indirect_inference.__doc__),
      (list(fe), doc_keys(estimation.emm.__doc__), list(fi), doc_keys(estimation.indirect_inference.__doc__)))
used_e = re.search(r'"used"\s+dict, keys \[(.*?)\]', " ".join(estimation.emm.__doc__.split())).group(1)
used_i = re.search(r'"used"\s+dict, keys \[(.*?)\]', " ".join(estimation.indirect_inference.__doc__.split())).group(1)
check("'used' has exactly the keys each docstring lists; the tables have the documented columns",
      list(fe["used"]) == re.findall(r'"(\w+)"', used_e) and list(fi["used"]) == re.findall(r'"(\w+)"', used_i)
      and list(fe["table"].columns) == ["estimate", "se", "z", "p", "ci_low", "ci_high"]
      and list(fe["starts"].columns) == ["start", "estimate", "j", "converged"]
      and list(fi["starts"].columns) == ["start", "estimate", "criterion", "converged"],
      (list(fe["used"]), list(fi["used"])))
check("a normal mean and sd through their own likelihood (exactly identified): emm returns the sample mean and sd "
      "(simulation error aside: within 3 SE sqrt(n/N)), J is 0 with p None",
      abs(fe["params"].iloc[0] - y.mean()) < 3 * fe["table"]["se"].iloc[0] and abs(fe["params"].iloc[1] - y.std()) < 3 * fe["table"]["se"].iloc[1]
      and fe["j_df"] == 0 and fe["j_p"] is None and fe["j"] < 1e-6 and fe["used"]["skill_version"] == reporting.SKILL_VERSION,
      (fe["params"].to_numpy(), y.mean(), y.std(), fe["j"]))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
