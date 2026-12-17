"""v2.9.0: general state space (proposal E4). The numbers of the new functions are tested in tests/test_state_space.py
(rule T4: tests by module); this file holds the checks of the release:

- the two new routing cases (state-space-missing, review-smoothed-backtest) and their graders, measured in Python and
  JavaScript on tests/corpora_v290.py (a tuning set and held-out sets) and against their own prompts;
- SKILL.md: only the two documented rows change (the description is unchanged), the rest is the v2.8.2 file;
- the rules of v2.9.0 in interpretation-rules.md, the review checklist, state-space-regimes.md §1b and time-series.md;
- version, CHANGELOG, VALIDATION.md rows.
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import grader_changes as GC  # noqa: E402  (documented verdict changes of v2.11.2)
import corpora_v290 as C  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402
import state_space as ss  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. routing cases and graders
CASES = {
    "review-smoothed-backtest": (C.SMOOTH_GOOD + C.SMOOTH_HELD_GOOD + C.SMOOTH_HELD2_GOOD + C.SMOOTH_R1_GOOD
                                 + C.SMOOTH_R2_GOOD,
                                 C.SMOOTH_BAD + C.SMOOTH_HELD_BAD + C.SMOOTH_HELD2_BAD + C.SMOOTH_R1_BAD
                                 + C.SMOOTH_R2_BAD),
    "state-space-missing": (C.MISS_GOOD + C.MISS_HELD_GOOD + C.MISS_R1_GOOD + C.MISS_R2_GOOD,
                            C.MISS_BAD + C.MISS_HELD_BAD + C.MISS_R1_BAD + C.MISS_R2_BAD + C.REFUSED_BY_DESIGN),
}
node = shutil.which("node")
for case, (good, bad) in CASES.items():
    d = ROOT / "econometrics" / "evals" / "routing" / case
    g_txt = (d / "graders" / "answer.md").read_text(encoding="utf-8")
    m = re.search(r"^pattern: '(.*)'$", g_txt, re.M)
    PAT = m.group(1) if m else ""
    prompt_md = (d / "prompt.md").read_text(encoding="utf-8")
    prompt = prompt_md.split("---", 2)[2]
    fired = (d / "graders" / "skill-fired.md").read_text(encoding="utf-8")
    check(f"{case}: prompt with front matter (description, routing tag, Skill allowed) and the two graders",
          prompt_md.startswith("---\ndescription:") and "routing" in prompt_md.split("---", 2)[1]
          and "Skill" in prompt_md.split("---", 2)[1] and "type: tool_used" in fired and "flags: i" in g_txt)
    pat = re.compile(PAT, re.I)
    check(f"{case}: the grader accepts every right answer of the tuning and held-out sets (Python)",
          PAT and all(pat.search(g) for g in good), [g for g in good if not pat.search(g)])
    check(f"{case}: the grader refuses every wrong answer, the prompt's own words included (Python)",
          PAT and not any(pat.search(b) for b in bad), [b for b in bad if pat.search(b)])
    check(f"{case}: the prompt itself does not satisfy the grader", PAT and not pat.search(prompt))
    if node:
        js = subprocess.run([node, "-e", "const r=new RegExp(process.argv[1],'i');const a=JSON.parse(process.argv[2]);"
                             "console.log(JSON.stringify(a.map(s=>r.test(s))))", PAT,
                             json.dumps(good + bad + [prompt])], capture_output=True, text=True)
        try:
            jv = json.loads(js.stdout)
        except json.JSONDecodeError:
            jv = None
        check(f"{case}: JavaScript gives the same verdicts as Python on every sentence",
              jv == [bool(pat.search(s)) for s in good + bad + [prompt]], js.stderr[:300])
    else:
        print(f"SKIP {case}: node not found (JavaScript check)")
pat_s = re.compile(re.search(r"^pattern: '(.*)'$", read("econometrics/evals/routing/review-smoothed-backtest/graders/"
                                                         "answer.md"), re.M).group(1), re.I)
pat_m = re.compile(re.search(r"^pattern: '(.*)'$", read("econometrics/evals/routing/state-space-missing/graders/"
                                                         "answer.md"), re.M).group(1), re.I)
# v2.12.17 (review r1, S2-2): the state-space grader takes only "handles the gaps without filling them" forms, so it
# now refuses the two state-space negations of this list ("interpole ... Kalman"); the others still pass.
_REFUSED_SINCE_V21217 = ["Não use filtro de Kalman nem modelo de nível local: interpole os meses faltantes e compare as médias.",
                         "Interpole os meses faltantes e depois rode um filtro de Kalman."]
check("KNOWN_FALSE_PASSES: the negations listed do pass (a presence grader cannot refuse them; read by hand in a "
      "round), except the two state-space ones that the grader refuses since v2.12.17",
      all(GC.as_before("review-smoothed-backtest", pat_s, s) or pat_m.search(s)
          for s in C.KNOWN_FALSE_PASSES if s not in _REFUSED_SINCE_V21217)
      and all(s in C.KNOWN_FALSE_PASSES and not pat_m.search(s) and not GC.as_before("review-smoothed-backtest", pat_s, s)
              for s in _REFUSED_SINCE_V21217))

# ------------------------------------------------------------------ 2. SKILL.md
SKILL_V282 = "d0a082c37f9580cd2f222c2cc220009dbc6c89fe59dd542ddf16da3b3b00eb14"   # git show 2ae839f:econometrics/SKILL.md
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.8.2")
check("SKILL.md minus the two documented v2.9.0 rows is the v2.8.2 file (nothing else changed)",
      not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest() == SKILL_V282, bad)
desc = lambda t: re.search(r'^description: "(.*)"$', t, re.M).group(1)  # noqa: E731
check("the description is unchanged (no full routing round needed)", desc(skill) == desc(undone))
# v2.10.0: the registry grows with each release; check the order of the first two, not the whole list (lesson of
# v2.6.8 and v2.7.0: a test that pins "the last version" breaks in the next one)
check("the registry holds the v2.9.0 pairs after the v2.8.1 ones", [v for v, _ in SC.CHANGES["SKILL.md"]][:2] == ["2.8.1",
                                                                                                                    "2.9.0"])
check("the routing row names unobserved_components and kalman_filter, and they exist",
      "`unobserved_components`, `kalman_filter`" in skill and callable(ss.unobserved_components)
      and callable(ss.kalman_filter) and callable(ss.kalman_steady_state))

# ------------------------------------------------------------------ 3. rules and references
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.9.0", 1)[1] if "## Rules added in v2.9.0" in ir else ""
check("interpretation-rules.md has a v2.9.0 section with the four rules (filtered vs smoothed, variance at zero, "
      "diffuse states, signal-to-noise)",
      all(w in sec for w in ("Filtered states for decisions", "boundary result", "diffuse initial states",
                             "signal-to-noise")), sec[:200])
check("the v2.9.0 rules cite the numbers tests/test_state_space.py measures (pile-up about a third, the LR 3.5, 17.3 "
      "and −10.3 across units, gains 0.347 and 0.312) and none of the approximate-diffuse ones of the first draft",
      "about a third" in sec and all(x in sec for x in ("3.5", "17.3", "−10.3", "0.347", "0.312"))
      and not any(x in sec for x in ("5.4", "−6.9", "29% of samples")))
rc = read("econometrics/references/review-checklist.md")
check("review-checklist.md asks about smoothed states in a backtest and variances at zero",
      any("smoothed state" in l_ and "variance estimated at zero" in l_ for l_ in rc.splitlines()))
ssr = read("econometrics/references/state-space-regimes.md")
check("state-space-regimes.md §1b: a table of which function answers which question, and the rules",
      "## 1b." in ssr and "| `unobserved_components` |" in ssr and "`fit_kalman_regression` (§1)" in ssr
      and "Filtered for decisions, smoothed for history" in ssr)
check("state-space-regimes.md §1b says how to walk forward: unobserved_components on the past, kalman_filter up to t "
      "with those variances, not statsmodels' defaults on the raw series (routing round of v2.9.0)",
      "**Walk-forward" in ssr and "`kalman_filter` on the data up to t" in ssr and "scale problem" in ssr)
ts = read("econometrics/references/time-series.md")
check("time-series.md §2 points to the model-based trend", "state_space.unobserved_components(y)" in
      ts.split("## 3.", 1)[0])
src = read("econometrics/scripts/state_space.py")
check("the module docstring lists the three functions and says which one to use",
      all(f in src.split('"""', 2)[1] for f in ("unobserved_components(", "kalman_steady_state(", "kalman_filter(",
                                                 "Which one:")))

# ------------------------------------------------------------------ 4. version, CHANGELOG, VALIDATION
cl = read("CHANGELOG.md")
heads = re.findall(r"^## v(\d+(?:\.\d+)+) — ", cl, re.M)
check("CHANGELOG has a v2.9.0 entry right before v2.8.2's", "2.9.0" in heads and "2.8.2" in heads
      and heads.index("2.9.0") + 1 == heads.index("2.8.2"), heads[:3])
e290 = cl.split("## v2.9.0 — ", 1)[1].split("\n## v", 1)[0] if "## v2.9.0 — " in cl else ""
check("the v2.9.0 entry names the three functions, the rules, both routing cases and the count",
      all(w in e290 for w in ("unobserved_components", "kalman_steady_state", "kalman_filter", "state-space-missing",
                              "review-smoothed-backtest", "interpretation-rules.md", "KNOWN_FALSE_PASSES"))
      and "CHECKS_PLACEHOLDER" not in e290, e290[-300:])
mk = json.loads(read(".claude-plugin/marketplace.json"))
vers = {p.get("version") for p in mk.get("plugins", [])}
check("SKILL_VERSION is 2.9.0 or later and equals the marketplace's version",
      tuple(int(x) for x in reporting.SKILL_VERSION.split(".")) >= (2, 9, 0) and vers == {reporting.SKILL_VERSION},
      (reporting.SKILL_VERSION, vers))
val = read("VALIDATION.md")
check("VALIDATION.md: the three new functions at level A and kalman_regression no longer at level D",
      all(f"| `state_space.{f}` | A |" in val for f in ("unobserved_components", "kalman_steady_state", "kalman_filter",
                                                        "kalman_regression")))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
