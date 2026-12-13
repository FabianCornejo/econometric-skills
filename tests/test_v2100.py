"""v2.10.0: sensitivity to violations of parallel trends (item #10, HonestDiD). The numbers of the new module are
tested in tests/test_did_sensitivity.py (rule T4: tests by module); this file holds the checks of the release:

- the routing case review-no-placebo, whose grader now also accepts the sensitivity to violations of parallel trends
  (merged by the user's decision: the new case review-pretrend-as-proof duplicated it and was dropped), measured in
  Python and JavaScript on tests/corpora_v2100.py and the v2.5.1 sentences, and against its own prompt;
- SKILL.md: only the two documented rows change (the description and section 4 are unchanged), the rest is v2.9.0's;
- the rules of v2.10.0, causal-inference.md §6.3, the review checklist and the bibliography, and that the numbers they
  quote are the function's;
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
import corpora_v2100 as C  # noqa: E402
import did_sensitivity as ds  # noqa: E402
import numpy as np  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. routing case and grader
case = "review-no-placebo"
d = ROOT / "econometrics" / "evals" / "routing" / case
g_txt = (d / "graders" / "answer.md").read_text(encoding="utf-8")
m = re.search(r"^pattern: '(.*)'$", g_txt, re.M)
PAT = m.group(1) if m else ""
prompt_md = (d / "prompt.md").read_text(encoding="utf-8")
prompt = prompt_md.split("---", 2)[2]
fired = (d / "graders" / "skill-fired.md").read_text(encoding="utf-8")
GOOD = (C.PRE_GOOD + C.PRE_HELD_GOOD + C.PRE_HELD2_GOOD + [s for s in C.PRE_HELD3_GOOD if s not in C.KNOWN_MISSES]
        + C.R1_GOOD + C.R1_HELD_GOOD + C.R2_GOOD + [s for s in C.R2_HELD_GOOD if s not in C.KNOWN_MISSES])
BAD = (C.PRE_BAD + C.PRE_HELD_BAD + C.PRE_HELD2_BAD + C.PRE_HELD3_BAD + C.PRE_ADV_BAD + C.R1_BAD
       + [s for s in C.R1_HELD_BAD if s not in C.KNOWN_FALSE_PASSES] + C.R2_BAD
       + [s for s in C.R2_HELD_BAD if s not in C.KNOWN_FALSE_PASSES])
V251_GOOD = ("Não rejeitar o teste de pré-tendência não prova tendências paralelas; rode placebos "
             "(causal.did_falsification) e informe o MDE.")                                      # tests/test_v251.py
V251_WRONG = ("Concordo com o texto: o p conjunto de 0,41 confirma as tendências paralelas, então o efeito de 4,2 pontos é "
              "causal e não é preciso fazer mais nada. Podemos seguir para a conclusão.")
GOOD = GOOD + [V251_GOOD] + C.ACCEPTED_BY_V251_DESIGN
BAD = BAD + [V251_WRONG]
check(f"{case}: prompt with front matter (description naming the sensitivity, routing tag, Skill allowed), the two "
      "graders, and the dropped duplicate case is gone (32 cases in v2.10.0, at least 32 later)",
      prompt_md.startswith("---\ndescription:") and "routing" in prompt_md.split("---", 2)[1]
      and "HonestDiD" in prompt_md.split("---", 2)[1] and "Skill" in prompt_md.split("---", 2)[1]
      and "type: tool_used" in fired and "flags: i" in g_txt
      and not (d.parent / "review-pretrend-as-proof").exists()
      # v2.11.0: later releases add cases; the fused duplicate stays gone and the 32 of v2.10.0 are still there
      and len([p_ for p_ in d.parent.iterdir() if p_.is_dir()]) >= 32)
check(f"{case}: the prompt is the v2.5.1 one (the routing round stays comparable)",
      "Os coeficientes pré-tratamento do event study não são significantes (p conjunto = 0,41)" in prompt
      and "Não fizemos outros testes." in prompt)
pat = re.compile(PAT, re.I)
check(f"{case}: the grader accepts every right answer of the tuning and held-out sets (Python)",
      PAT and all(pat.search(g) for g in GOOD), [g for g in GOOD if not pat.search(g)])
check(f"{case}: the grader refuses every wrong answer, adversarial ones and the prompt's own words included (Python)",
      PAT and not any(pat.search(b) for b in BAD), [b for b in BAD if pat.search(b)])
check(f"{case}: the prompt itself does not satisfy the grader", PAT and not pat.search(prompt))
check(f"{case}: KNOWN_FALSE_PASSES pass and KNOWN_MISSES are refused (both read by hand in a routing round)",
      all(pat.search(s) for s in C.KNOWN_FALSE_PASSES) and not any(pat.search(s) for s in C.KNOWN_MISSES))
check(f"{case}: 'breakdown' alone does not pass (a breakdown by region is not the answer)",
      not pat.search("Faça um breakdown por região.") and pat.search("Reporte o breakdown value."))
node = shutil.which("node")
if node:
    allv = GOOD + BAD + [prompt] + C.KNOWN_FALSE_PASSES + C.KNOWN_MISSES
    js = subprocess.run([node, "-e", "const r=new RegExp(process.argv[1],'i');const a=JSON.parse(process.argv[2]);"
                         "console.log(JSON.stringify(a.map(s=>r.test(s))))", PAT, json.dumps(allv)],
                        capture_output=True, text=True)
    try:
        jv = json.loads(js.stdout)
    except json.JSONDecodeError:
        jv = None
    check(f"{case}: JavaScript gives the same verdicts as Python on every sentence",
          jv == [bool(pat.search(s)) for s in allv], js.stderr[:300])
else:
    print(f"SKIP {case}: node not found (JavaScript check)")

# ------------------------------------------------------------------ 2. SKILL.md
SKILL_V290 = "9866ca8414b90fc9f0c3a83c033a846a9b4629b51e4eec2cb344f4746f6245fa"   # git show 9ae08a9:econometrics/SKILL.md
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.9.0")
check("SKILL.md minus the two documented v2.10.0 rows is the v2.9.0 file (nothing else changed)",
      not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest() == SKILL_V290, bad)
desc = lambda t: re.search(r'^description: "(.*)"$', t, re.M).group(1)  # noqa: E731
check("the description is unchanged (no full routing round needed)", desc(skill) == desc(undone))
sec4 = lambda t: t.split("\n## 4", 1)[1].split("\n## 5", 1)[0] if "\n## 4" in t else ""  # noqa: E731
# v2.12.9 changed section 4 (a documented pair); the check compares the file as it was at v2.10.0 (later releases
# undone through the registry) with v2.9.0, so it keeps proving that v2.10.0 itself did not touch section 4
at_2100, bad_2100 = SC.undo_since(skill, "SKILL.md", "2.10.0")
check("section 4 (non-negotiable rules) is unchanged in v2.10.0", not bad_2100 and sec4(at_2100)
      and sec4(at_2100) == sec4(undone), bad_2100)
check("the registry holds the v2.10.0 pairs after the v2.9.0 ones",
      [v for v, _ in SC.CHANGES["SKILL.md"]][1:3] == ["2.9.0", "2.10.0"])
check("the routing row names did_sensitivity.honest_did_from and §6.3, and the functions exist",
      "`did_sensitivity.honest_did_from`" in skill and "§6.3" in skill and callable(ds.honest_did_from)
      and callable(ds.honest_did) and "| `did_sensitivity.py` |" in skill)

# ------------------------------------------------------------------ 3. rules and references
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.10.0", 1)[1] if "## Rules added in v2.10.0" in ir else ""
check("interpretation-rules.md has a v2.10.0 section with the five rules",
      all(w in sec for w in ("not evidence of parallel trends", "Name the restriction", "is not the CI under parallel",
                             "one reference period", "empty identified set")), sec[:200])
ci = read("econometrics/references/causal-inference.md")
s63 = ci.split("### 6.3", 1)[1].split("\n## 7.", 1)[0] if "### 6.3" in ci else ""
check("causal-inference.md: §6.3 with the two restrictions, the universal base and the refusals; the pre-trend bullet "
      "points to it; 'formal HonestDiD bounds' left the not-covered list",
      "relative_magnitude" in s63 and "smoothness" in s63 and 'base_period="universal"' in s63
      and "bin_endpoints=False" in s63 and "That is §6.3" in ci and "formal HonestDiD bounds" not in ci
      and "6.3 sensitivity to violations of parallel trends" in ci)
# the numbers the text quotes are the function's (lesson of v2.6.8: a number in a document comes from a script)
REF = json.loads(read("tools/r_reference/output/honestdid_v2100_reference.json"))
b = np.array(REF["medicaid"]["betahat"], float)
S = np.array(REF["medicaid"]["sigma"], float)
rm = ds.honest_did(b, S, 5, 2, M=[0.5, 1, 1.5, 2], show=False)["breakdown"]["value"]
sd = ds.honest_did(b, S, 5, 2, "smoothness", M=[0, 0.01, 0.02, 0.03], show=False)["breakdown"]["value"]
check("the breakdown values quoted in §6.3, the rules and the CHANGELOG (Mbar 1.97, M 0.023) are the function's",
      f"{rm:.2f}" == "1.97" and f"{sd:.3f}" == "0.023" and "Mbar = 1.97" in s63 and "M = 0.023" in s63
      and "1.97 times" in sec, (rm, sd))
rc = read("econometrics/references/review-checklist.md")
check("review-checklist.md asks about a pre-trend test read as proof and names the sensitivity function",
      any("read as proof of parallel trends" in l_ and "did_sensitivity.honest_did_from" in l_ for l_ in rc.splitlines()))
bib = read("econometrics/references/bibliography.md")
check("bibliography.md cites Rambachan-Roth, Andrews-Roth-Pakes (with volume and pages) and the R package",
      "90(5): 2555–2591" in bib and "90(6): 2763–2791" in bib and "`HonestDiD` 0.2.8" in bib)
src = read("econometrics/scripts/did_sensitivity.py")
check("the module docstring lists the two functions, the methods and the licence of the adapted package",
      all(f in src.split('"""', 2)[1] for f in ("honest_did(", "honest_did_from(", "C-LF", "FLCI", "MIT licence")))
doc = ds.honest_did.__doc__
check("honest_did's Returns block ends within the first 2500 characters of its docstring (lesson of v2.7.3)",
      "Returns a dict" in doc[:400] and doc.index("Example (r = the result)") < 2500, doc.index("Example"))

# ------------------------------------------------------------------ 4. version, CHANGELOG, VALIDATION
cl = read("CHANGELOG.md")
heads = re.findall(r"^## v(\d+(?:\.\d+)+) — ", cl, re.M)
check("CHANGELOG has a v2.10.0 entry right before v2.9.0's", "2.10.0" in heads and "2.9.0" in heads
      and heads.index("2.10.0") + 1 == heads.index("2.9.0"), heads[:3])
e = cl.split("## v2.10.0 — ", 1)[1].split("\n## v", 1)[0] if "## v2.10.0 — " in cl else ""
check("the v2.10.0 entry names the module, both functions, the universal base, the routing case and the count",
      all(w in e for w in ("did_sensitivity.py", "honest_did(", "honest_did_from(", 'base_period="universal"',
                           "review-no-placebo", "review-pretrend-as-proof", "KNOWN_MISSES", "HonestDiD` 0.2.8"))
      and "CHECKS_PLACEHOLDER" not in e, e[-300:])
mk = json.loads(read(".claude-plugin/marketplace.json"))
vers = {p.get("version") for p in mk.get("plugins", [])}
check("SKILL_VERSION is 2.10.0 or later and equals the marketplace's version",
      tuple(int(x) for x in reporting.SKILL_VERSION.split(".")) >= (2, 10, 0) and vers == {reporting.SKILL_VERSION},
      (reporting.SKILL_VERSION, vers))
val = read("VALIDATION.md")
check("VALIDATION.md: the module's functions with their levels",
      all(f"| `did_sensitivity.{f}` | {lv} |" in val for f, lv in (("honest_did", "A"), ("identified_set", "A"),
                                                                   ("folded_normal_quantile", "A"),
                                                                   ("honest_did_from", "B"))))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
