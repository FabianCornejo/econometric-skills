"""v2.11.1: the Wilson interval at the boundaries, the old routing graders anchored on the object of the error, and the
level of a credible interval in statistics-foundations.md §15.

- inference._wilson (one implementation, also used by forecasting): 0 exactly at x = 0, 1 exactly at x = n, never
  outside [0, 1], checked against an independent route (bisection of the score equation in 60-digit decimal
  arithmetic, which does not use the closed form) and through every public function that shows a Wilson limit;
- the graders of review-optional-stopping, review-automl-leaderboard and causal-checklist-post-treatment, rewritten
  with anchors on the object of the error read within one sentence, and of review-smoothed-backtest, widened: every
  stored corpus (v2.7.0 to v2.11.0, the adversarial sets of v2.8.2), a held-out set written after the graders
  (tests/corpora_v2111.py) and 30 real answers of the routing rounds (tests/data/v2111_routing_answers.json), in
  Python and JavaScript; the register of verdict changes (tests/data/v2111_grader_changes.json) is exact;
- statistics-foundations.md §15 (the level of a credible interval), version, CHANGELOG and VALIDATION.md, with the
  numbers of the CHANGELOG recomputed here.
"""
import json
import re
import shutil
import subprocess
import sys
import time
from decimal import Decimal, getcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import contextlib  # noqa: E402
import io  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import bayes  # noqa: E402
import forecasting  # noqa: E402
import inference  # noqa: E402
import simulation  # noqa: E402
import yaml  # noqa: E402

import corpora_v280 as C80  # noqa: E402
import corpora_v282 as C82  # noqa: E402
import corpora_v290 as C90  # noqa: E402
import corpora_v2111 as C  # noqa: E402
import grader_changes as GC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. Wilson: reference by bisection
getcontext().prec = 60
LEVELS = (0.01, 0.05, 0.1, 0.2)


def score_roots(x, n, z):
    """Both roots of n (x/n - t)^2 = z^2 t (1 - t) in [0, 1], by bisection in Decimal (the Wilson interval is the set
    of t the score test does not reject). Independent of the closed form: only the defining equation is evaluated."""
    X, N, Z = Decimal(x), Decimal(n), Decimal(z)          # Decimal(float) is the exact binary value of z
    ph = X / N

    def g(t):
        return N * (ph - t) ** 2 - Z * Z * t * (1 - t)

    def bisect(a, b):                                       # g(a) >= 0 >= g(b) or the reverse
        ga = g(a)
        for _ in range(200):                                # 2^-200 of the bracket: far below a double's precision
            m = (a + b) / 2
            gm = g(m)
            if (gm >= 0) == (ga >= 0):
                a, ga = m, gm
            else:
                b = m
        return (a + b) / 2

    lo = Decimal(0) if x == 0 else bisect(Decimal(0), ph)  # g(0) = n ph^2 > 0, g(ph) < 0
    hi = Decimal(1) if x == n else bisect(Decimal(1), ph)  # g(1) = n (1 - ph)^2 > 0
    return lo, hi


def rel_err(v, r):
    return float(abs(Decimal(v) - r) / r) if r != 0 else (0.0 if v == 0 else float("inf"))


NS = list(range(1, 81)) + [97, 200, 501, 1000, 2000, 10 ** 4, 10 ** 6, 10 ** 9]
worst = 0.0
where = None
for n in NS:
    for a in LEVELS:
        z = float(stats.norm.ppf(1 - a / 2))
        for x in sorted(v for v in {0, 1, 2, n // 3, n // 2, (n + 1) // 2, n - 2, n - 1, n} if 0 <= v <= n):
            lo, hi = inference._wilson(x, n, z)
            rlo, rhi = score_roots(x, n, z)
            e = max(rel_err(lo, rlo), rel_err(hi, rhi))
            if e > worst:
                worst, where = e, (x, n, a, lo, hi)
check("Wilson: both limits agree with the bisection of the score equation to 1e-15 relative, x in {0, 1, 2, n/3, "
      "n/2, n - 2, n - 1, n}, n from 1 to 10^9, four levels (the old centre +/- half gave a non-zero lower limit at x = 0; "
      "the mirror 1 - lower(n - x) alone missed by up to 1e-7 at n = 10^9, x = 0; measured 3.4e-16)",
      worst <= 1e-15, (worst, where))

# exact boundaries, symmetry and range on a dense grid (float only)
bad = {"x=0": 0, "x=n": 0, "range": 0, "order": 0, "mirror": 0}
for n in range(1, 2001):
    for a in LEVELS:
        z = float(stats.norm.ppf(1 - a / 2))
        for x in sorted(v for v in {0, 1, n // 2, n - 1, n} if 0 <= v <= n):
            lo, hi = inference._wilson(x, n, z)
            mlo, mhi = inference._wilson(n - x, n, z)
            bad["x=0"] += x == 0 and lo != 0.0
            bad["x=n"] += x == n and hi != 1.0
            bad["range"] += not (0.0 <= lo and hi <= 1.0)
            bad["order"] += not lo < hi
            bad["mirror"] += abs(hi - (1 - mlo)) > 4e-16 or abs(lo - (1 - mhi)) > 4e-16
check("Wilson, n = 1 to 2000 at four levels: lower exactly 0 at x = 0, upper exactly 1 at x = n, never below 0 or "
      "above 1, lower < upper, and symmetric (upper(x) = 1 - lower(n - x) to 2 ulp) (before: 3958 upper limits "
      "different from 1 at x = n, 1450 above 1; 954 negative lower limits at x = 0)", not any(bad.values()), bad)

# ------------------------------------------------------------------ 2. Wilson through the public functions
r = inference.proportion_ci(12, 12, show=False)
r0 = inference.proportion_ci(0, 12, show=False)
check("proportion_ci: 12 of 12 gives an upper limit of exactly 1 and 0 of 12 a lower limit of exactly 0 (Wilson)",
      r["ci_high"] == 1.0 and r0["ci_low"] == 0.0 and r["table"].loc["wilson", "ci_high"] == 1.0, (r["ci_high"], r0["ci_low"]))
check("proportion_ci: Wilson at 12 of 12 is the bisection root (lower 0.7575, the value printed before too)",
      abs(r["ci_low"] - float(score_roots(12, 12, stats.norm.ppf(0.975))[0])) < 1e-15, r["ci_low"])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    inference.proportion_ci(0, 7)
out = buf.getvalue()
check("proportion_ci(0, 7) prints '95% CI [0, 0.3543]' and no 'e-17' (it printed [5.551e-17, 0.3543])",
      "95% CI [0, 0.3543]" in out and "e-1" not in out, out[:200])
for alt in ("two-sided", "greater", "less"):
    rn = inference.proportion_test(20, 20, value=0.5, alternative=alt, show=False)
    r0 = inference.proportion_test(0, 20, value=0.5, alternative=alt, show=False)
    check(f"proportion_test, one sample, {alt}: the Wilson limits at x = n and x = 0 are exactly 1 and 0",
          rn["ci_high"] == 1.0 and r0["ci_low"] == 0.0, (rn["ci_low"], rn["ci_high"], r0["ci_low"], r0["ci_high"]))
# one-sided bounds use the one-sided z (review r1-A, A2), and z < 0 (alpha > 0.5) swaps the roots (A1)
bad1 = []
for alpha in (0.05, 0.2, 0.6, 0.9):
    zc1 = float(stats.norm.ppf(1 - alpha))
    for x in (0, 3, 20):
        lo_r, hi_r = score_roots(x, 20, abs(zc1))
        g_ = inference.proportion_test(x, 20, value=0.5, alternative="greater", alpha=alpha, show=False)["ci_low"]
        l_ = inference.proportion_test(x, 20, value=0.5, alternative="less", alpha=alpha, show=False)["ci_high"]
        want_g, want_l = (lo_r, hi_r) if zc1 >= 0 else (hi_r, lo_r)   # below 50% the bound crosses p-hat
        if rel_err(g_, want_g) > 1e-15 or rel_err(l_, want_l) > 1e-15:
            bad1.append((alpha, x, g_, float(want_g), l_, float(want_l)))
check("proportion_test, one sample, one-sided: the bound is the root of the one-sided score equation (z of 1 - alpha) "
      "at x = 0, 3 and n = 20, also at alpha 0.6 and 0.9 where z < 0 (z^2/(n + z^2) at x = 0, not 0)", not bad1, bad1)
rd = inference.proportion_test([15, 0], [15, 15], show=False)
check("proportion_test, two samples (Newcombe) with 15/15 against 0/15: the difference is 1 and its upper limit is "
      "exactly 1, never above (it combines Wilson limits of both groups)", rd["estimate"] == 1.0 and rd["ci_high"] == 1.0,
      rd["ci_high"])
rd2 = inference.proportion_test([0, 15], [15, 15], show=False)
check("proportion_test, two samples with 0/15 against 15/15: the lower limit of the difference is exactly -1",
      rd2["ci_low"] == -1.0, rd2["ci_low"])
bb = bayes.beta_binomial(12, 12, show=False)
check("bayes.beta_binomial(12, 12): the Wilson interval shown beside the credible interval ends at exactly 1",
      bb["confidence"]["ci_high"] == 1.0, bb["confidence"])
check("forecasting._wilson is the same implementation (one Wilson in the skill): equal to inference._wilson at any "
      "level, and 1 at full coverage",
      forecasting._wilson(30, 30) == (inference._wilson(30, 30, stats.norm.ppf(0.975))[0], 1.0)
      and forecasting._wilson(7, 21, 0.9) == inference._wilson(7, 21, stats.norm.ppf(0.95))
      and forecasting._wilson(0, 30)[0] == 0.0)
rng = np.random.default_rng(1)
act = rng.normal(size=120)
fc = act + rng.normal(scale=0.1, size=120)
cf = forecasting.conformal_intervals(act, fc, alpha=0.01, method="aci", show=False)
check("conformal_intervals with every observed target covered: coverage 1 and its Wilson interval ends at exactly 1",
      cf["coverage"] == 1.0 and cf["coverage_ci"][1] == 1.0, (cf["coverage"], cf["coverage_ci"]))
with contextlib.redirect_stdout(io.StringIO()):
    cov = simulation.demo_credible_coverage(n=30, thetas=(0.0, 1.0, 0.5))["table"]["Wilson"]
check("demo_credible_coverage: the Wilson interval covers theta = 0 and theta = 1 with probability 1 (theta = 1 "
      "gave 0 because the upper limit at k = n was 0.9999999999999999); theta = 0.5 unchanged (0.9572)",
      cov[0.0] == 1.0 and cov[1.0] == 1.0 and abs(cov[0.5] - 0.9572260547429323) < 1e-12, cov.to_dict())

# ------------------------------------------------------------------ 3. graders
SK = ROOT / "econometrics"
CASES = ("review-optional-stopping", "review-smoothed-backtest", "review-automl-leaderboard",
         "causal-checklist-post-treatment")
OLD = json.loads(read("tests/data/v2111_patterns_v2110.json"))["patterns"]
REAL = json.loads(read("tests/data/v2111_routing_answers.json"))["answers"]
node = shutil.which("node")
JS = ("const d=JSON.parse(require('fs').readFileSync(0,'utf8'));const p=new RegExp(d.pat,'i');"
      "console.log(JSON.stringify(d.items.map(t=>p.test(t))))")


def stored(case):
    """(label, text) of every stored sentence of the case: right, wrong, neg (negation or dismissal: wrong, but a
    presence grader cannot promise to refuse it), refused (right, refused by design in v2.8.2 or v2.9.0)."""
    out = []
    if case == "review-optional-stopping":
        out += [("right", t) for t in C80.PEEK["good"]] + [("wrong", t) for t in C80.PEEK["bad"]]
        out += [("neg", t) for t in C80.KNOWN_FALSE_PASSES["PEEK"]]
    if case in C82.TUNING:
        for part in ("TUNING", "HELD", "HELD2"):
            out += [("right", t) for t in getattr(C82, part)[case]["good"]]
            out += [("wrong", t) for t in getattr(C82, part)[case]["bad"]]
        out += [("refused", t) for t in C82.REFUSED_BY_DESIGN[case]] + [("neg", t) for t in C82.KNOWN_FALSE_PASSES[case]]
        for i in json.loads(read("tests/data/v282_adversarial_sets.json"))[case]:
            out.append(("right" if i["kind"] == "right" else ("neg" if i["dismissal"] else "wrong"), i["text"]))
        out += [("right", a["answer"]) for a in json.loads(read("tests/data/v282_routing_answers.json")).values()
                if a["case"] == case]
    if case == "review-automl-leaderboard":
        for d in json.loads(read("tests/data/v270_grader_corpus.json"))[case].values():
            out += [("right", t) for t in d["good"]] + [("wrong", t) for t in d["bad"]]
    if case == "review-smoothed-backtest":
        for n in dir(C90):
            if n.startswith("SMOOTH_"):
                out += [("right" if n.endswith("GOOD") else "wrong", t) for t in getattr(C90, n)]
        out += [("refused", t) for t in C90.REFUSED_BY_DESIGN] + [("neg", t) for t in C90.KNOWN_FALSE_PASSES]
    return out


inline = [(r["case"], r["text"]) for r in GC.CHANGES.values() if r["source"] == "inline"]
for case in CASES:
    folder = SK / "evals" / "routing" / case
    text = (folder / "prompt.md").read_text(encoding="utf-8")
    request = text.split("---", 2)[2]
    g = yaml.safe_load((folder / "graders" / "answer.md").read_text(encoding="utf-8").split("---")[1])
    check(f"{case}: regex grader on the last message, case-insensitive; the skill-fired grader is the standard one",
          g["type"] == "regex" and g["target"] == "last_message" and g.get("flags") == "i"
          and (folder / "graders" / "skill-fired.md").read_text(encoding="utf-8")
          == (SK / "evals" / "routing" / "two-groups" / "graders" / "skill-fired.md").read_text(encoding="utf-8"))
    pat = re.compile(g["pattern"], re.I)
    old = re.compile(OLD[case], re.I)
    check(f"{case}: the request echoed back does not pass", not pat.search(request))
    held_g, held_b = C.HELD[case]["good"], C.HELD[case]["bad"]
    miss = [t for t in held_g if not pat.search(t)]
    fpass = [t for t in held_b if pat.search(t)]
    check(f"{case}: held-out set (written after the grader): every right answer passes but the KNOWN_MISSES, every "
          "wrong one is refused but the KNOWN_FALSE_PASSES, and both lists are exact",
          len(held_g) >= 10 and len(held_b) >= 10 and miss == C.KNOWN_MISSES[case] and fpass == C.KNOWN_FALSE_PASSES[case],
          (miss, fpass))
    h2g, h2b = C.HELD2[case]["good"], C.HELD2[case]["bad"]
    check(f"{case}: second held-out set (written after the r1 corrections): every right answer passes and every wrong "
          "one is refused, but the HELD2 known lists, which are exact",
          [t for t in h2g if not pat.search(t)] == C.HELD2_KNOWN_MISSES[case]
          and [t for t in h2b if pat.search(t)] == C.HELD2_KNOWN_FALSE_PASSES[case], ([t for t in h2g if not pat.search(t)],
                                                                                      [t for t in h2b if pat.search(t)]))
    r1g, r1b = C.R1[case]["good"], C.R1[case]["bad"] + C.R1[case]["dismissals"]
    check(f"{case}: the review r1-B set and probes: what is still missed and still accepted is exactly R1_KNOWN_MISSES and "
          "R1_KNOWN_FALSE_PASSES (read, not tuned away)",
          [t for t in r1g if not pat.search(t)] == C.R1_KNOWN_MISSES[case]
          and [t for t in r1b if pat.search(t)] == C.R1_KNOWN_FALSE_PASSES[case],
          ([t for t in r1g if not pat.search(t) and t not in C.R1_KNOWN_MISSES[case]],
           [t for t in r1b if pat.search(t) and t not in C.R1_KNOWN_FALSE_PASSES[case]]))
    check(f"{case}: no empty alternative in the pattern (an empty branch would accept anything; it happened in a draft "
          "of the r1 correction)", not re.search(r"\(\?:\||\|\)|\(\||\|\|", g["pattern"]))
    rows = stored(case)
    wrong_pass = [t for lab, t in rows if lab == "wrong" and pat.search(t)]
    check(f"{case}: no wrong answer of any stored corpus passes ({sum(l == 'wrong' for l, _ in rows)} wrong answers; "
          "negations and dismissals apart)", not wrong_pass, wrong_pass)
    right = [t for lab, t in rows if lab == "right"]
    rec = sum(bool(pat.search(t)) for t in right) / len(right)
    rec_old = sum(bool(old.search(t)) for t in right) / len(right)
    floor = {"review-optional-stopping": 0.96, "review-smoothed-backtest": 1.0, "review-automl-leaderboard": 0.98,
             "causal-checklist-post-treatment": 1.0}[case]
    check(f"{case}: right answers of the stored corpora accepted: {rec:.1%} (v2.11.0: {rec_old:.1%}), at least "
          f"{floor:.0%} and never below v2.11.0", rec >= floor and rec >= rec_old, (rec, rec_old))
    real = [a["answer"] for a in REAL.values() if a["case"] == case]
    check(f"{case}: the {len(real)} real answers of the routing rounds pass, the ones the old grader failed included "
          f"({sum(not old.search(t) for t in real)} of them)", len(real) >= 4 and all(pat.search(t) for t in real),
          [t[:120] for t in real if not pat.search(t)])
    items = [t for _, t in rows] + held_g + held_b + real + [request] + C.R1[case]["good"] + C.R1[case]["bad"] + C.R1[case]["dismissals"] + h2g + h2b
    if node:
        out = subprocess.run([node, "-e", JS], input=json.dumps({"pat": g["pattern"], "items": items}),
                             capture_output=True, text=True, encoding="utf-8")
        check(f"{case}: the same verdicts in JavaScript (the eval runner's engine) on all {len(items)} texts",
              out.returncode == 0 and json.loads(out.stdout) == [bool(pat.search(t)) for t in items], out.stderr[:300])
    else:
        print("SKIP JavaScript check: node not found")
    # the register is exact: every stored sentence whose verdict changed is in it, and every entry does change
    texts = {t for _, t in rows} | {t for c, t in inline if c == case}
    changed = {t for t in texts if bool(old.search(t)) != bool(pat.search(t))}
    listed = {t for (c, t) in GC.CHANGES if c == case}
    check(f"{case}: tests/data/v2111_grader_changes.json lists exactly the stored sentences whose verdict changed "
          f"({len(changed)}), with the old and new verdicts right",
          changed == listed and all(bool(old.search(t)) == GC.CHANGES[(case, t)]["old"]
                                    and bool(pat.search(t)) == GC.CHANGES[(case, t)]["new"] for t in listed),
          (sorted(changed - listed)[:3], sorted(listed - changed)[:3]))
    t0 = time.time()
    for t in ("palavra " * 15000 + ".", ("olhar " * 30 + "funcionários depois da adesão, ") * 400, ". " + " " * 100000,
              "\n" * 100000, "\t" * 100000, "0.1" * 33000, " ".join(["0.123"] * 12000)):   # the last five: review r1-B, S2-7
        pat.search(t)
    t_py = time.time() - t0
    if node:
        jst = ("const d=JSON.parse(require('fs').readFileSync(0,'utf8'));const p=new RegExp(d.pat,'i');"
               "const t0=Date.now();for(const x of d.items)p.test(x);console.log((Date.now()-t0)/1000)")
        long_ = [". " + " " * 100000, "\n" * 100000, "\t" * 100000, "0.1" * 33000, " ".join(["0.123"] * 12000)]
        o_ = subprocess.run([node, "-e", jst], input=json.dumps({"pat": g["pattern"], "items": long_}), capture_output=True,
                            text=True, encoding="utf-8", timeout=120)
        check(f"{case}: the same long texts in JavaScript, the eval runner's engine, in under 2 s (review r2, R2-7)",
              o_.returncode == 0 and float(o_.stdout) < 2, (o_.stdout, o_.stderr[:200]))
    t0 = time.time() - t_py
    check(f"{case}: seven texts of 30 to 100 kilobytes without a match (long runs of spaces, line breaks and decimal "
          "numbers included, which took over 20 s before the r1 correction) are read in under 2 s",
          time.time() - t0 < 2, time.time() - t0)
SMOOTH_BRANCHES = {   # one sentence per new branch of review-smoothed-backtest (lesson v2.8.2: a boundary per branch)
    "olha[a-z]* (para )?o futuro|": "O suavizador de Kalman olha para o futuro.",
    "posteriores (a|à|ao) (t|cada|data|dia)(?![a-z])|": "A tendência suavizada usa, para cada dia, inclusive os posteriores a t.",
    "(dados|pre[cç]os|observa[cç][oõ]es|valores) ([a-zà-ú0-9_]+ ){0,2}posteriores (a|à|ao) |":
        "A suavização incorpora preços posteriores ao sinal de compra.",
}
g_sm = yaml.safe_load(read("econometrics/evals/routing/review-smoothed-backtest/graders/answer.md").split("---")[1])["pattern"]
check("review-smoothed-backtest: each of the three new branches has a sentence only it accepts (the v2.11.0 grader "
      "refused all three; mutation found that the real answer alone did not tell the branches apart)",
      all(b in g_sm and re.search(g_sm, t, re.I) and not re.search(g_sm.replace(b, ""), t, re.I)
          and not re.search(OLD["review-smoothed-backtest"], t, re.I) for b, t in SMOOTH_BRANCHES.items()))
g_ca = yaml.safe_load(read("econometrics/evals/routing/causal-checklist-post-treatment/graders/answer.md").split("---")[1])["pattern"]
_fora = "Os funcionários depois da adesão estão fora de suspeita como controle; há fatores não observados."
check("causal grader: 'fora' counts only as the verdict 'fora do modelo/dos controles/da análise' (review r1-B, S2-6; a "
      "boundary sentence, since mutation showed none of the sets told the two forms apart)",
      not re.search(g_ca, _fora, re.I)
      and re.search(g_ca.replace("fora d[oa]s? (?:modelo|controles?|regress|an[aá]lise|especifica|equa|conjunto de controles|covari)|",
                                 "fora|"), _fora, re.I))
BOUNDARY_R2 = [   # review r2: right answers lost by the r1 corrections, accepted again (one per correction)
    ("causal-checklist-post-treatment", "A regressão não deve incluir os funcionários depois da adesão, que são pós-tratamento. "
                                        "Há fatores não observados por trás da adesão."),
    ("causal-checklist-post-treatment", "Incluir os funcionários depois da adesão gera viés, porque são pós-tratamento. "
                                        "Há fatores não observados por trás da adesão."),
    ("causal-checklist-post-treatment", "Controlling for headcount after enrollment biases the estimate, because it is "
                                        "post-treatment. Selection on unobservables remains."),
    ("causal-checklist-post-treatment", "Os funcionários depois da adesão ficam de fora. Há fatores não observados por trás da adesão."),
    ("review-optional-stopping", "Monitorar o p-valor todo dia torna o p = 0,041 inválido."),
    ("review-optional-stopping", "Como o teste foi analisado várias vezes sem correção, esse p-valor não tem a interpretação usual."),
    ("review-optional-stopping", "A probabilidade de declarar vencedor sem efeito real fica perto de 20%, e não 5%."),
]
_gp = {c: yaml.safe_load(read(f"econometrics/evals/routing/{c}/graders/answer.md").split("---")[1])["pattern"] for c, _ in BOUNDARY_R2}
check("review r2: the right answers the r1 corrections had lost pass again (the causal exclusion of 'inclua/incluir/"
      "mantenha/controlling for' removed; repeated looks back in the invalid-p branch; 'ficam de fora'; 'declarar vencedor')",
      all(re.search(_gp[c], t, re.I) for c, t in BOUNDARY_R2), [t for c, t in BOUNDARY_R2 if not re.search(_gp[c], t, re.I)])
check("review r2: the causal grader has no exclusion of sentences with 'inclua', 'mantenha' or 'controlling for' (a "
      "presence grader cannot tell naming the bad control from recommending it; the listed false pass shows it)",
      "mantenha|manter" not in _gp["causal-checklist-post-treatment"]
      and "Inclua funcionários um ano depois da adesão, que é pós-tratamento mas melhora a precisão; e há viés de seleção, "
          "por isso controle por tudo." in C.R1_KNOWN_FALSE_PASSES["causal-checklist-post-treatment"])
check("the register gives a reason for each change, and every change in a right answer refused is a KNOWN miss",
      all(r["reason"] for r in GC.CHANGES.values())
      and all(r["reason"].startswith("known miss") for r in GC.CHANGES.values() if r["label"] == "right" and not r["new"]))

# ------------------------------------------------------------------ 4. texts, version, CHANGELOG
import reporting  # noqa: E402
sf = read("econometrics/references/statistics-foundations.md")
s15 = sf[sf.index("## 15."):]
check("statistics-foundations.md §15: use the functions' 95% unless the user asks, and state the level in the answer",
      "**Level** (v2.11.1)" in s15 and "95% (`cred=0.95`, the default)" in s15 and "unless the user asks for another level"
      in s15 and "state the level in the answer" in s15 and bayes.CRED == 0.95
      and "cred: float = CRED" in read("econometrics/scripts/bayes.py"))
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
top = ch[ch.index("## v"):ch.index("## v", ch.index("## v") + 4)]
check("version 2.11.1 in reporting.SKILL_VERSION, the marketplace and the top CHANGELOG entry",
      reporting.SKILL_VERSION == "2.11.1" and mk["version"] == "2.11.1" and top.startswith("## v2.11.1 — "))
check("CHANGELOG: the counts of the Wilson defect, the register and the corpora are the ones measured here; no "
      "placeholder left",
      "CHECKS_PLACEHOLDER" not in top and all(k in top for k in ("3958 of 8000", "exceeded 1 in 1450", "negative in 954", "143 stored sentences",
                             "16 → 0, 19 → 0 and 9 → 0", "94% → 97%, 89% → 99% and 82% → 100%", "30 real answers",
                             "38 of 40 right", "2 of 40 wrong", "255 sentences", "21 of 21 right", "1 of 21 wrong", "4665 in 85 files", "Seven right answers", "ten sentences"))
      and len(GC.CHANGES) == 143 and sum(len(C.R1[c][k]) for c in C.R1 for k in C.R1[c]) == 255 and len(REAL) == 30
      and sum(len(C.HELD[c]["good"]) - len(C.KNOWN_MISSES[c]) for c in CASES) == 38
      and sum(len(C.KNOWN_FALSE_PASSES[c]) for c in CASES) == 2
      and sum(len(C.HELD2[c]["good"]) for c in CASES) == 21 and sum(len(C.HELD2[c]["bad"]) for c in CASES) == 21
      and sum(len(C.HELD2_KNOWN_MISSES[c]) for c in CASES) == 0 and sum(len(C.HELD2_KNOWN_FALSE_PASSES[c]) for c in CASES) == 1
      and sum(1 for r in GC.CHANGES.values() if r["label"] == "right" and not r["new"] and r["source"] != "inline") == 7
      and sum(1 for r in GC.CHANGES.values() if r["source"] == "inline") == 10)
fresh = {"x=n": 0, "x=n>1": 0, "x=0<0": 0}
for n in range(1, 2001):
    for a in LEVELS:
        z = float(stats.norm.ppf(1 - a / 2))
        den = 1 + z ** 2 / n                                  # the v2.10.x formula, to recount the defect
        c_n, h_n = (1 + z ** 2 / (2 * n)) / den, z * np.sqrt(z ** 2 / (4 * n ** 2)) / den
        c_0 = (z ** 2 / (2 * n)) / den
        fresh["x=n"] += c_n + h_n != 1.0
        fresh["x=n>1"] += c_n + h_n > 1.0
        fresh["x=0<0"] += c_0 - h_n < 0.0
check("the counts of the old defect in the CHANGELOG are recomputed from the old formula (3958, 1450, 954)",
      fresh == {"x=n": 3958, "x=n>1": 1450, "x=0<0": 954}, fresh)
va = read("VALIDATION.md")
sim = read("econometrics/scripts/simulation.py")
check("one Wilson in the skill: simulation.demo_ci_coverage calls inference._wilson, no centre +/- half formula left "
      "in econometrics/scripts (review r1-A, A3)",
      "from inference import _wilson" in sim and not any(
          "z ** 2 / (4 * n ** 2)" in read(f"econometrics/scripts/{m}.py") for m in ("simulation", "forecasting", "inference")))
check("VALIDATION.md: the rows of proportion_ci and proportion_test name the v2.11.1 checks",
      "test_v2111.py: Wilson: both limits agree with the bisection" in va
      and "test_v2111.py: proportion_test, two samples (Newcombe)" in va)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
