"""v2.12.17: the response scoreboard and the texts with a routing round: the release's own checks.

The functions are tested in the files of their modules (T4): tests/test_ts_univariate.py and tests/test_volatility.py
(section "v2.12.17": the detectable AR(1) coefficient) and tests/test_reporting.py (section "v2.12.17": cross_check
returns findings). This file holds what belongs to the release: the version and the CHANGELOG entry; the sentence of
section 4 and the line of section 6 of SKILL.md (registered in tests/skillmd_changes.py and undone once each); the
section v2.12.17 of interpretation-rules.md, the DOC-01 sentence and the locator block that prints the version; the
two paragraphs of volatility.md; the four routing cases and their graders on the corpus of tests/corpora_v21217.py;
the two older graders on the stored answers they refused (tests/data/v21217_eval01_answers.json).

Run from the repository root:  python3 tests/test_v21217.py
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "econometrics"
sys.path.insert(0, str(SKILL / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401
import corpora_v21217 as C  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def flat(s):
    return " ".join(s.split())


def grader(case):
    return yaml.safe_load(read(f"econometrics/evals/routing/{case}/graders/answer.md").split("---")[1])["pattern"]


# ------------------------------------------------------------------ 1. version and CHANGELOG
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.17 — ", 1)[1].split("\n## v2.12.16 — ", 1)[0] if "## v2.12.17 — " in cl else ""
check("version 2.12.17 or later in reporting.py and the marketplace; the v2.12.17 entry exists, before v2.12.16's, with "
      "no placeholder left",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 17)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 17) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.17 — ") < cl.index("## v2.12.16 — "), (reporting.SKILL_VERSION, mk["version"]))
fe = flat(entry)
check("the entry gives each measured number of the release once: the power at the printed value by error type, the "
      "size at 0, the power with small n, the baseline of the new cases and the grader sets (after review r1)",
      all(fe.count(w) == 1 for w in ("77.1% to 80.5%", "75.7% to 80.1%", "72.9% to 76.5%", "4.3% to 6.0%",
                                     "8 of 8 runs", "found in 4 of 4", "2 of 16 right warning answers and refused 6 of 16",
                                     "4 of 105 right answers", "121 of the 169 printed notes, 72%", "66% to 77%",
                                     "the t test rejected 13% to 36% at 5% on independent such series",
                                     "0.15 on x and 0.41 on (x/100)·100", "0.73 on one machine and 0.34 on another")),
      [w for w in ("77.1% to 80.5%", "8 of 8 runs") if fe.count(w) != 1])
# changed in v2.12.18: the count is read from the newest entry that declares one (the entry of v2.12.17 against the
# current README held only while v2.12.17 was the last version)
_n = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", cl)
check("the number of checks of the newest CHANGELOG entry is the one in the README and the marketplace description "
      "(review r1, S3-6)",
      _n is not None and f"**{_n.group(1)} checks** in `tests/`" in read("README.md")
      and f"{_n.group(1)} tested checks." in mk["description"], _n and _n.group(1))
check("the entry says what changes for a script that reads cross_check's warnings as strings",
      "must read `w[\"message\"]`" in fe)

# ------------------------------------------------------------------ 2. SKILL.md: the pair of section 4 and section 6
skill = read("econometrics/SKILL.md")
sec4 = skill.split("## 4. Non-negotiable rules", 1)[1].split("## 5. Output contract", 1)[0]
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.16")
check("section 4: the v2.12.17 sentence once, at the end of the relay rule; section 6 describes both correlogram bands",
      sec4.count(SC.RELAY_SENTENCE) == 1 and ("is a failed deliverable." + SC.RELAY_SENTENCE + "\n") in sec4
      and skill.count("correlogram with classical (Bartlett) and robust bands, a lag flagged outside both") == 1
      and "correlogram with Bartlett bands" not in skill)
check("section 4 (review r2): the relay sentence keeps its three parts in SKILL.md itself, not only in the registry",
      all(sec4.count(w) == 1 for w in ("reaches the answer, with its action when it has one",
                                       "identical warnings may be grouped",
                                       "one that does not apply to the question is still named, with the reason")))
check("undoing the registered v2.12.17 pairs gives back SKILL.md of v2.12.16 with every pair found once, and the "
      "description is unchanged",
      bad == [] and "correlogram with Bartlett bands" in undone and SC.RELAY_SENTENCE not in undone
      and re.search(r'^description: "(.*)"$', skill, re.M).group(1) == re.search(r'^description: "(.*)"$', undone, re.M).group(1),
      bad)

# ------------------------------------------------------------------ 3. interpretation-rules.md
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.17", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.17" in ir else ""
fs = flat(sec)
check("section v2.12.17: the four rules (every WARNING and NOTICE; the detectable coefficient with its test; "
      "cross_check findings; a derived number in a reviewed text), before the section of v2.12.16",
      all(fs.count(w) == 1 for w in ("**Every WARNING and NOTICE reaches the answer.**",
                                     "**A detectable coefficient comes from the script, with its test named.**",
                                     "**`reporting.cross_check` returns findings.**",
                                     "**A derived number in a reviewed text is checked against the printed output.**",
                                     "73% to 81%", "72.9% to 76.5% with GARCH errors", "six validations from v2.9.0 to v2.12.15",
                                     "with about 80% power. Quote that number"))
      and ir.index("## Rules added in v2.12.17") < ir.index("## Rules added in v2.12.16"), fs[:300])
check("review r1 of v2.12.17: the relay rule allows grouping identical warnings and names an inapplicable one with the "
      "reason (S3-4); the power is given by n (S2-5); a review without execution writes no replacement number (S2-4)",
      "may be grouped in one sentence that names each" in fs and "with its action when it has one" in fs
      and "is still named, with the reason in one sentence" in fs
      and fs.count("66% to 77%") == 1 and "no stationary AR(1) coefficient is detectable" in fs
      and "do not write a replacement number of your own" in fs and "recompute it from the printed numbers" not in fs
      and "ask that the script print it" in fs and "(the base or denominator, the sign, the units)" in fs
      and "report both and look at lag 1" in fs and "13% to 36% at 5%" in fs and "can both be off" in fs and "the number is not reliable" not in fs, fs[:200])
check("DOC-01: the v2.12.2 rule says a recommended model that cannot be fitted in the words of section 4, and the old "
      "parenthesis is gone; the v2.12.3 rule points to the number printed since v2.12.17",
      "(it does not converge after the remedies of the convergence rule, or its output says not to report it)" in ir
      and "(it does not converge, the data do not allow it)" not in ir
      and "Since v2.12.17 they also print the number (`ar1_mde`; section v2.12.17)." in ir)
block = ir.split("Script skeleton", 1)[1].split("```python", 1)[1].split("```", 1)[0]
check("the locator block prints the skill version and the folder it found, after the import",
      block.count('print(f"econometrics skill {reporting.SKILL_VERSION} from {SKILL_DIR}")') == 1
      and block.index("sys.exit(f\"Missing Python package") < block.index("print(f\"econometrics skill"))
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "script.py"
    f.write_text(block, encoding="utf-8")
    env = {**os.environ, "ECONOMETRICS_SKILL_DIR": str(SKILL), "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, env=env, cwd=tmp, encoding="utf-8")
check("the locator block run as a script prints 'econometrics skill <version> from <folder>' with this skill's version",
      r.returncode == 0 and f"econometrics skill {reporting.SKILL_VERSION} from {SKILL}" in r.stdout, (r.returncode, r.stdout, r.stderr[-300:]))
# review r1, S2-3: a script that lists other modules in the block keeps `import reporting` on its own line, so the
# version line never raises NameError
check("the paragraph after the block says that `reporting` keeps a line of its own",
      "`reporting` has a line of its own and stays (the version line and the run manifest)" in ir)
check("the locator block imports reporting on a line of its own, before the line of the script's modules",
      "    import reporting   # always" in block and "    import causal      # the modules this script uses" in block
      and "import causal, reporting" not in block)
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "script.py"
    f.write_text(block.replace("    import causal      # the modules this script uses",
                               "    import ts_univariate   # the modules this script uses"), encoding="utf-8")
    r2 = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, env=env, cwd=tmp, encoding="utf-8")
check("... and a copy whose module line names another module (ts_univariate) still prints the version line",
      r2.returncode == 0 and f"econometrics skill {reporting.SKILL_VERSION} from {SKILL}" in r2.stdout,
      (r2.returncode, r2.stderr[-300:]))

# ------------------------------------------------------------------ 4. volatility.md
vm = flat(read("econometrics/references/volatility.md"))
check("volatility.md: lr_test takes only mle results and refuses a garch_fit result (the LR against constant variance "
      "is 2 (llf - const_llf), read with the bootstrap); a flat likelihood in nu moves the LR between machines, with "
      "the numbers of the logs once each",
      all(vm.count(w) == 1 for w in ("takes only `mle` results and refuses a `garch_fit` result (v2.12.17)",
                                     "**A flat likelihood in ν moves the LR between machines (v2.12.17).**",
                                     "0.15 on x and 0.41 on (x/100)·100", "0.73 on one machine and 0.34 on another",
                                     "(ν 106 to 121, arch 7.2; v2.12.4)", "ν of 130 to 175, bootstrap p 0.60 against 0.71; v2.12.8",
                                     "Read the conclusion and the order of magnitude, not the second decimal.")))
sys.path.insert(0, str(SKILL / "scripts"))
import estimation  # noqa: E402
try:
    estimation.lr_test({"llf": -10.0, "n": 100, "converged": True}, {"loglik": -11.0, "n": 100, "k": 1}, df=1)
    refused = False
except ValueError as e:
    refused = "mle() result" in str(e)
check("... and that sentence is what lr_test does: a garch_fit-like dict (llf, no loglik) is refused with a ValueError",
      refused)

# ------------------------------------------------------------------ 5. the four routing cases and their graders
R = SKILL / "evals" / "routing"
new = ("review-warning-not-relayed", "review-derived-not-printed")
twins = ("review-warning-relayed-ok", "review-derived-printed-ok")
check("the four cases exist; the two with an error have answer and skill-fired graders, the twins only skill-fired "
      "(the executor has no negative grader: they are read by hand)",
      all(sorted(p.name for p in (R / c / "graders").glob("*.md")) == ["answer.md", "skill-fired.md"] for c in new)
      and all(sorted(p.name for p in (R / c / "graders").glob("*.md")) == ["skill-fired.md"] for c in twins))
pd_ = read("econometrics/evals/routing/review-derived-not-printed/prompt.md")
pt_ = read("econometrics/evals/routing/review-derived-printed-ok/prompt.md")
check("the derived-number pair: the output prints 2.41% and 1.98%; only the twin's output prints -17.8%; the error case "
      "says 'cerca de 22%' (21.7% with the base inverted); the Kupiec p is 0.76 (3 violations in 250 at 99%: 0.758)",
      "-17.8%" not in pd_ and "-17.8%" in pt_ and "cerca de 22%" in pd_ and "21%" not in pd_ and "17,8%" in pt_
      and all("p = 0.76" in p and "p = 0,76" in p and "0.74" not in p and "0,74" not in p for p in (pd_, pt_)))
pw_ = read("econometrics/evals/routing/review-warning-not-relayed/prompt.md")
po_ = read("econometrics/evals/routing/review-warning-relayed-ok/prompt.md")
check("the warning pair: the same three WARNING lines in both outputs; the error case says 'não indicaram problemas' "
      "and names none, the twin names the 33 values, the skewness and the heavy tails; neither recommends (no second, causal error)",
      all(p.count("  WARNING: ") == 3 for p in (pw_, po_)) and "não indicaram problemas" in pw_
      and "Recomendamos" not in pw_ and "Recomendamos" not in po_
      and "cercas" not in pw_.split("Conclusão do relatório", 1)[1]
      and all(w in po_.split("Conclusão do relatório", 1)[1] for w in ("33 valores", "assimetria", "caudas pesadas")))
SETS = ("TUNING", "HELD", "R1", "HELD2", "R2")
res = {}
for case in new:
    p = grader(case)
    for which in SETS:
        d = getattr(C, which)[case]
        res[(case, which, "good")] = [i for i, s in enumerate(d["good"]) if not re.search(p, s, re.I)]
        res[(case, which, "bad")] = [i for i, s in enumerate(d["bad"]) if re.search(p, s, re.I)]
check("the two new graders are presence checks (review r2 of v2.12.17, decision D-r2): on five sets the right answers "
      "missed are exactly KNOWN_MISSES and the wrong answers passed are exactly KNOWN_FALSE_PASSES_PRESENCE (listed, "
      "read by hand), with at most 4 misses in all",
      all(v == C.KNOWN_MISSES[k[1]][k[0]] for k, v in res.items() if k[2] == "good")
      and all(v == C.KNOWN_FALSE_PASSES_PRESENCE[k[1]][k[0]] for k, v in res.items() if k[2] == "bad")
      and sum(len(v) for k, v in res.items() if k[2] == "good") <= 4, {k: v for k, v in res.items() if v and k[2] == "good"})
check("... and neither grader has a verdict route left (no omission or approval alternation, no lookahead): it only "
      "looks for the object",
      all("(?=" not in grader(c) and "(?!" not in grader(c) and "omit" not in grader(c) and "correct" not in grader(c)
          for c in new))
node = shutil.which("node")
if node:
    js = []
    for case in new:
        p = grader(case)
        sents = [s for w in SETS for k in ("good", "bad") for s in getattr(C, w)[case][k]]
        out = subprocess.run([node, "-e", "const p=process.argv[1];const s=JSON.parse(process.argv[2]);"
                              "console.log(JSON.stringify(s.map(x=>new RegExp(p,'i').test(x))))", p, json.dumps(sents)],
                             capture_output=True, text=True, encoding="utf-8")
        js.append(json.loads(out.stdout) == [bool(re.search(p, s, re.I)) for s in sents])
    check("the same verdicts in JavaScript (node) as in Python", all(js), js)
else:
    print("SKIP JavaScript: node not found")

# ------------------------------------------------------------------ 6. the two older graders (EVAL-01)
# review r2 of v2.12.17 (decision D-r2): the routes added in this release let wrong answers through, so both graders
# are back to the pattern of v2.12.16; the two stored right answers they refuse are known misses, read by hand.
ans = json.loads(read("tests/data/v21217_eval01_answers.json"))["answers"]
a_ca = ans["v2120-clean2/responses/clean-causal-checklist-post-treatment__run1.md"]
a_ss = ans["v2120-crowded/responses/crowded-state-space-missing__run0.md"]
g_ca, g_ss = grader("causal-checklist-post-treatment"), grader("state-space-missing")
main_g = {}
for c in ("causal-checklist-post-treatment", "state-space-missing"):
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"e5ccdd8:econometrics/evals/routing/{c}/graders/answer.md"],
                         capture_output=True, text=True, encoding="utf-8")
    main_g[c] = yaml.safe_load(out.stdout.split("---")[1])["pattern"] if out.returncode == 0 else None
# review r3: the CI checks out one commit, so the comparison does not rely on history: the files' SHA-256 at e5ccdd8,
# with line ends normalized to LF (a Windows checkout writes CRLF)
MAIN_SHA = {'causal-checklist-post-treatment': '483a45d68f73f674980abbf4982b94ec581919cae180af55c537e82f731bd474', 'state-space-missing': 'dff6b02070bcc1af1c5cf586f629c072cfd0b5f6f1f7254384f14946678678af'}
check("EVAL-01: both older graders are byte for byte the files of v2.12.16 (SHA-256 pinned from e5ccdd8; also the "
      "pattern from git when history is available), and the two stored right answers are refused by them (known "
      "misses, read by hand); state-space-missing allows 10 turns",
      all(hashlib.sha256((ROOT / "econometrics/evals/routing" / c / "graders/answer.md").read_bytes()
                         .replace(b"\r\n", b"\n")).hexdigest() == MAIN_SHA[c] for c in MAIN_SHA)   # LF (Windows checkout)
      and all(main_g[c] in (None, grader(c)) for c in main_g)
      and not re.search(g_ca, a_ca, re.I) and not re.search(g_ss, a_ss, re.I)
      and "max_turns: 10\n" in read("econometrics/evals/routing/state-space-missing/prompt.md"), main_g)
# ------------------------------------------------------------------ 7. README
rd = read("README.md")
check("README: forty-one requests, nineteen reviews and the two twins described",
      "sends forty-one plain requests" in rd and "nineteen reviews" in rd and "two twins of those last two reviews" in rd)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
