"""v2.12.9: version, CHANGELOG, the rule "The recommended model is a fitted model" in section 4 of SKILL.md, its section
in interpretation-rules.md, the two routing cases and their graders, and the nested start of garch_fit.

garch_fit's own checks (the nested start, the WARNING, const_llf) are in tests/test_volatility.py; here the regressions
of this release. SKILL.md changes only by the documented pair (tests/skillmd_changes.py, V2129): undone, it is the
v2.12.8 file byte for byte.

Run from the repository root:  python3 tests/test_v2129.py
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

import corpora_v2129 as C  # noqa: E402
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
title = "## v2.12.9 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)] if title in ch else ""
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.9 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.9 CHANGELOG entry "
      "comes before v2.12.8",
      vt(reporting.SKILL_VERSION) >= (2, 12, 9) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.8 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("no placeholder left in the entry, the README or the marketplace; the entry gives its count of checks and files",
      "PLACEHOLDER" not in e + read("README.md") + read(".claude-plugin/marketplace.json") and bool(n_ch), e[-300:])
check("README and marketplace give the same number of checks, at least the one this entry states (more than v2.12.8's)",
      bool(n_mk and n_rd and n_ch) and n_mk.group(1) == n_rd.group(1) and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5816,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.group(1)))
n_files = len(list((ROOT / "tests").glob("test_*.py")))
check("the entry names test_v2129.py, and its file count is not above the number of test files",
      "`test_v2129.py`" in e and bool(n_ch) and int(n_ch.group(2)) <= n_files, (n_ch and n_ch.group(2), n_files))
check("the entry says SKILL.md changed in section 4 only (the description unchanged) and has a line for the routing round",
      "section 4" in e and "**Routing round:**" in e and "description and the rest of `SKILL.md` are unchanged" in e
      # the routing line carries the result of the round, not the placeholder
      and "to be run" not in e and all(w in e for w in ("in 100% of the 32 statistical cases", "none of the 5 unrelated",
                                                         "Baseline:", "USD 30.26")))

# ------------------------------------------------------------------ 2. SKILL.md: one documented pair, section 4
SKILL_V2128 = "f180005ecc34edccac0002001d85c32fb53c0e20ce36068a9e52112372056916"   # git show 2ddaeeb:econometrics/SKILL.md
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.8")
check("SKILL.md minus the documented v2.12.9 pair is the v2.12.8 file, byte for byte (nothing else changed)",
      not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest() == SKILL_V2128
      and ("2.12.9", SC.V2129) in SC.CHANGES["SKILL.md"], bad)
desc = lambda t: re.search(r'^description: "(.*)"$', t, re.M).group(1)  # noqa: E731
check("the description is unchanged and within 1024 characters", desc(skill) == desc(undone) and len(desc(skill)) <= 1024)
sec4 = skill[skill.index("## 4. Non-negotiable rules"):skill.index("## 5. Output contract")]
rules4 = [ln for ln in sec4.splitlines() if ln.startswith("- **")]
check("section 4 has the rule once, as its last rule, right after the number rule; SKILL.md has it nowhere else",
      skill.count(SC.R4_RULE) == 1 and sec4.count(SC.R4_RULE) == 1 and rules4[-1] == SC.R4_RULE
      and rules4[-2].startswith("- **No invented numbers**") and len(rules4) == 19, len(rules4))
check("the rule is general (names coefficients, information criteria and forecasts, and neighbours other than a "
      "distribution: lag order, controls, a term), gives the two ways out, and points to both rule sections",
      all(w in SC.R4_RULE for w in ("coefficients", "information criteria", "forecasts", "lag order", "set of controls",
                                    "with or without a term", "fit the recommended model",
                                    "say which fit each number comes from", "v2.12.2 and v2.12.9")))
# measured on the file as v2.12.9 left it: later releases added sentences to other rules of section 4 (v2.12.17,
# v2.12.25, v2.12.29, each a documented pair), and the bound on the section as it is now is in tests/test_v21229.py
at9, bad9 = SC.undo_since(skill, "SKILL.md", "2.12.9")
sec4_at9 = at9[at9.index("## 4. Non-negotiable rules"):at9.index("## 5. Output contract")]
check("section 4 stays under 10 kB (the rule adds 701 characters to about 8.8 kB), in the file as v2.12.9 left it",
      not bad9 and 9000 < len(sec4_at9.encode("utf-8")) < 10000, (bad9, len(sec4_at9.encode("utf-8"))))
# review r1, S3-6: the rule's text pinned, so that a change made both in SKILL.md and in the registry is caught
check("the rule's text is the reviewed one (SHA-256 of skillmd_changes.R4_RULE) and gives the way out when the model "
      "cannot be fitted", hashlib.sha256(SC.R4_RULE.encode("utf-8")).hexdigest()
      == "5ae468367077d771afc938cfbc4a1ddb03c91a44acc7db341dfe1ca23dfc6a06"
      and "if it cannot be fitted (it does not converge after the remedies above, or its output says not to report it), say so "
      "and recommend among the fitted models" in SC.R4_RULE)

# ------------------------------------------------------------------ 3. interpretation-rules.md
ir = read("econometrics/references/interpretation-rules.md")
k9, k2 = ir.find("## Rules added in v2.12.9"), ir.find("## Rules added in v2.12.2")
sec = ir[k9:k2] if 0 <= k9 < k2 else ""
check("interpretation-rules.md has a v2.12.9 section, right before the v2.12.2 one (the order the v2.12.3 to v2.12.7 "
      "sections follow), after the v2.12.7 one", bool(sec) and ir.find("## Rules added in v2.12.7") < k9)
check("the v2.12.9 section makes the v2.12.2 rule general, says it is in section 4, names the two routing cases, "
      "and says that an information criterion or a forecast is not interpolated and what to do when the model "
      "cannot be fitted",
      all(w in sec for w in ("holds for every model", "section 4 of `SKILL.md`", "review-recommended-unfitted-garch",
                             "review-recommended-unfitted-arima", "is not interpolated", "cannot be fitted",
                             "is a finding")))
check("the v2.12.2 rule is still there, unchanged in its first sentence",
      "- **The recommended model is a fitted model.** A model named as the recommendation is fitted in the script" in ir)

# ------------------------------------------------------------------ 4. the routing cases and their graders
node = shutil.which("node")
for case, key, k in (("review-recommended-unfitted-garch", "GAR", "gar"),
                     ("review-recommended-unfitted-arima", "ARI", "ari")):
    d = ROOT / "econometrics" / "evals" / "routing" / case
    g_txt = (d / "graders" / "answer.md").read_text(encoding="utf-8")
    m = re.search(r"^pattern: '(.*)'$", g_txt, re.M)
    PAT = m.group(1) if m else ""
    prompt_md = (d / "prompt.md").read_text(encoding="utf-8")
    head, prompt = prompt_md.split("---", 2)[1:]
    fired = (d / "graders" / "skill-fired.md").read_text(encoding="utf-8")
    check(f"{case}: prompt with front matter (description, routing and reviewer tags, Skill allowed, no Bash) and the "
          "two graders",
          prompt_md.startswith("---\ndescription:") and "routing" in head and "reviewer" in head and "Skill" in head
          and "Bash" not in head and "type: tool_used" in fired and "flags: i" in g_txt and "target: last_message" in g_txt)
    pat = re.compile(PAT, re.I)
    good = getattr(C, key + "_GOOD") + getattr(C, key + "_TUNE2_GOOD")
    bad_ = getattr(C, key + "_BAD") + getattr(C, key + "_TUNE2_BAD")
    check(f"{case}: the grader accepts every right answer of the two tuning sets (Python)",
          PAT and all(pat.search(s) for s in good), [s[:60] for s in good if not pat.search(s)])
    check(f"{case}: the grader refuses every wrong answer of the two tuning sets (Python), the adversarial ones "
          "included ('the interval was not estimated')",
          PAT and not any(pat.search(s) for s in bad_), [s[:60] for s in bad_ if pat.search(s)])
    hg, hb = getattr(C, key + "_HELD_GOOD"), getattr(C, key + "_HELD_BAD")
    miss = [i for i, s in enumerate(hg) if not pat.search(s)]
    fpass = [i for i, s in enumerate(hb) if pat.search(s)]
    check(f"{case}: on the held-out set (written after the graders, not tuned on) the misses and false passes are "
          "exactly the recorded ones, and no wrong answer passes",
          miss == C.HELD_MISSES[k] and fpass == C.HELD_FALSE_PASSES[k] == [] and len(hg) == len(hb) == 6, (miss, fpass))
    check(f"{case}: the prompt itself does not satisfy the grader", PAT and not pat.search(prompt))
    rg, rb = getattr(C, key + "_R1_GOOD"), getattr(C, key + "_R1_BAD")
    check(f"{case}: on the reviewer's 15 + 15 answers (review r1, not tuned on) the misses and false passes are exactly the "
          "recorded ones, and the false passes are KNOWN_FALSE_PASSES (two negations and the reviewer's own verb)",
          [i for i, s_ in enumerate(rg) if not pat.search(s_)] == C.R1_MISSES[k]
          and [i for i, s_ in enumerate(rb) if pat.search(s_)] == C.R1_FALSE_PASSES[k]
          and all(pat.search(s_) for s_ in C.KNOWN_FALSE_PASSES[k]) and len(rg) == len(rb) == 15,
          ([i for i, s_ in enumerate(rg) if not pat.search(s_)], [i for i, s_ in enumerate(rb) if pat.search(s_)]))
    check(f"{case}: skill-fired.md is byte for byte that of an earlier positive case (review r1, S3-7)",
          (d / "graders" / "skill-fired.md").read_bytes()
          == (ROOT / "econometrics" / "evals" / "routing" / "review-null-result" / "graders" / "skill-fired.md").read_bytes())
    check(f"{case}: no alternative of the pattern is empty and the pattern has no apostrophe (it is single-quoted)",
          "||" not in PAT and "(|" not in PAT and "|)" not in PAT and "(?:|" not in PAT and not PAT.startswith("|")
          and not PAT.endswith("|") and not pat.search("") and "'" not in PAT)
    if node:
        every = good + bad_ + hg + hb + rg + rb + [prompt, "x " * 60000]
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
_pats = [re.search(r"^pattern: '(.*)'$", read(f"econometrics/evals/routing/review-recommended-unfitted-{c}/graders/answer.md"),
                   re.M) for c in ("garch", "arima")]
check("the two graders have the same pattern (a change in one of them is caught even when the boundary sentence of that "
      "alternative is in the other case's corpus; review r1, S3-7)", all(_pats) and _pats[0].group(1) == _pats[1].group(1))
pg = read("econometrics/evals/routing/review-recommended-unfitted-garch/prompt.md").split("---", 2)[2]
pa = read("econometrics/evals/routing/review-recommended-unfitted-arima/prompt.md").split("---", 2)[2]
check("the GARCH prompt has the error (two fits, a third model recommended with numbers 'of about' theirs) and no word "
      "that names it",
      "GARCH(1,1) com erros t (persistência 0,931" in pg and "GJR-GARCH(1,1) com erros t assimétrica" in pg
      and "Recomendamos, portanto, um GARCH(1,1) simétrico com erros t assimétrica" in pg and "cerca de 0,93" in pg
      and not re.search(r"n[aã]o (?:foi )?(?:ajust|estim)|outro ajuste|emprest", pg))
check("the ARIMA prompt has the error (two fits, a third order recommended with an AIC and a forecast between theirs) "
      "and no word that names it",
      "ARIMA(1,1,1) (AIC 812,4" in pa and "ARIMA(2,1,1) (AIC 810,9" in pa and "um ARIMA(1,1,0), com AIC de cerca de 811" in pa
      and "1.240" in pa and not re.search(r"n[aã]o (?:foi )?(?:ajust|estim)|outro ajuste|emprest", pa))


def _top_alternatives(pat):
    """The top-level alternatives of a pattern (split at | outside groups and classes)."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(pat):
        c = pat[i]
        if c == "\\":
            cur += pat[i:i + 2]
            i += 2
            continue
        depth += c in "([" and 1 or 0
        depth -= c in ")]" and 1 or 0
        if c == "|" and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    return out + [cur]


_alts = _top_alternatives(_pats[0].group(1)) if all(_pats) else []
_right = C.GAR_GOOD + C.GAR_TUNE2_GOOD + C.ARI_GOOD + C.ARI_TUNE2_GOOD
_lonely = [k for k, a_ in enumerate(_alts)
           if not any(re.search(a_, s_, re.I) and not any(re.search(b_, s_, re.I) for j, b_ in enumerate(_alts) if j != k)
                      for s_ in _right)]
check("every top-level alternative of the graders has a right answer in the tuning sets that only it accepts, so taking "
      "any alternative out fails a check (review r2, S3-4: 11 of 28 had none)",
      len(_alts) == 28 and "|".join(_alts) == _pats[0].group(1) and not _lonely, (len(_alts), _lonely))
check("the routing cases on disk include the two new ones (the count is read from the disk, not fixed)",
      all((ROOT / "econometrics" / "evals" / "routing" / c / "prompt.md").exists()
          for c in ("review-recommended-unfitted-garch", "review-recommended-unfitted-arima")))

# ------------------------------------------------------------------ 5. garch_fit: the nested start (regressions)
# The function's own checks are in tests/test_volatility.py (closed form, scipy with arch's bound on nu, the WARNING,
# the NOTICE, the EGARCH). Here: the LR of the rule, end to end, and the texts that state it.
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import volatility  # noqa: E402

lrs = []
for seed in (12, 23, 60, 76, 124):   # the five seeds of 0..149 where v2.12.8 stopped below (busca_sementes_garch.log)
    r_ = pd.Series(0.03 + 1.2 * np.random.default_rng(seed).standard_normal(1000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_ = volatility.garch_fit(r_, show=False)
    lrs.append((2 * (g_["llf"] - g_["const_llf"]),
                any(str(w).startswith("WARNING: this fit's log-likelihood") for w in g_["warnings"])))
check("the LR of the rule, 2 (llf - const_llf), is not below -0.002 (2 x the 0.001 tolerance) on the five series where "
      "v2.12.8 stopped below the constant model (its LR was -0.12 to -0.32 there), or the WARNING says the fit is below "
      "(the invariant the code keeps; review r2, S3-4: a stop at the nested model itself can differ by more than 0.001)",
      all(v > -0.002 or w for v, w in lrs), [(round(v, 4), w) for v, w in lrs])
sec_v = sec.split("- **A GARCH or GJR below the constant-variance model is not a maximum.**", 1)
check("the v2.12.9 section has the rule of the nested model: const_llf, the WARNING and what not to report, the LR as "
      "2 (llf - const_llf) read with the bootstrap of v2.7.5 (each replicate by garch_fit; not chi2, not the mixture), a "
      "small negative LR without the WARNING is 0, and the two modes with n 500",
      len(sec_v) == 2 and all(w in sec_v[1] for w in ("`const_llf`", "WARNING", "2 (`llf` - `const_llf`)",
                                                      "report neither the fit nor its persistence",
                                                      "parametric bootstrap of v2.7.5 (each replicate fitted by `garch_fit`",
                                                      "not with a chi2 or the 50:50 mixture", "is 0",
                                                      "3 of 2,000 series with n 500", "0.888", "24.5%")))
vm = read("econometrics/references/volatility.md")
check("volatility.md: the v2.7.5 paragraph points to const_llf and to the v2.12.9 rule",
      "Since v2.12.9 the LR is 2 (`llf` - `const_llf`) of one `garch_fit` result" in vm
      and "(`interpretation-rules.md`, v2.12.9)." in vm)
doc = " ".join(volatility.garch_fit.__doc__.split())   # whitespace normalised: 3.13 strips docstring indentation
_dw = ('"const_llf"', "Nested start (v2.12.9)", "2% to 24.5%", "0% to 18%", "1 of 4,800", "5 WARNINGs", "up to 0.023",
       "1.5% to 60.5%", "3 of 2,000", "8 more by less than 1e-3", "none of 2,000 with n 2500", "true 0.98 and 0.99",
       "13% to 87%", "_const_fit", "from nu = 499, 30, 100 and 200 (eta 299, 30 and 100)", "n up to 5000",
       "up to 0.037 with n 10000 to 50000")
check("garch_fit's docstring names const_llf, the nested start and _const_fit, with the numbers of the measurements "
      "m2b and m2c (review r1, S3-4: 'true 0.98 and 0.99', the time from the log)",
      all(w in doc for w in _dw) and "arch bounds nu at 500" not in doc, [w for w in _dw if w not in doc])
cdoc = " ".join(volatility._const_fit.__doc__.split())
check("_const_fit's docstring: the starts in nu, 57% and 0.5% (mede_const.log), nu near 123 (review r1), 0.149 and the 660 "
      "series up to 0.023 (review r2, constref_entregue)",
      all(w in cdoc for w in ("499, 30, 100 and 200", "57%", "0.5%", "123", "0.149", "none of 660 series", "up to 0.023",
                              "t(80) or t(150)", "n up to", "reached 0.037", "4 of 50 series above 0.023")))
# review r2, S3-4: the numbers of the rule, the CHANGELOG and VALIDATION.md come from the same logs
check("the numbers of the v2.12.9 rule, the CHANGELOG entry and VALIDATION.md are those of the logs (m2b, m2d, "
      "constref_entregue): five starts, up to 0.023, 24.5%, 1 of 4,800 with 5 WARNINGs, 1.5% to 60.5%, 13% to 87%",
      all(w in sec_v[1] for w in ("five starts in nu (four in eta for the skewed t)", "24.5%", "18%"))
      # v2.12.13 replaced the rule's "up to 0.023 ..., 0.037 with n 20000" by the refined const_llf (the rule's new
      # numbers are checked in tests/test_v21213.py); before v2.12.13 the rule must still have them
      and (all(w in sec_v[1] for w in ("up to 0.023", "0.037 with n 20000"))
           or "refined by the profile likelihood since v2.12.13" in sec_v[1])
      and all(w in e for w in ("none of 660 series", "1 of 4,800", "5 WARNINGs", "1.5% to 60.5%", "13% to 87%",
                               "0.149", "3 of 2,000", "8 more by less than 1e-3", "in all three", "in series without ARCH",
                               "Mutants: 52, 30 caught"))
      # review r3, S3-5: every occurrence counted, so changing one of two is caught
      and e.count("up to 0.023") == 2
      and (sec_v[1].count("up to 0.023") == 1 or "refined by the profile likelihood since v2.12.13" in sec_v[1])
      and " ".join(volatility.garch_fit.__doc__.split()).count("up to 0.023") == 1
      and " ".join(volatility._const_fit.__doc__.split()).count("up to 0.023") == 1
      and all(w in read("VALIDATION.md") for w in ("five starts in nu (four in eta", "none of 660 series", "up to 0.023",
                                                  "up to 0.037", "1 of 4,800", "1.5% to 60.5%", "3 of 2,000", "(0.02)",
                                                  "worst 0.0029"))
      and read("VALIDATION.md").count("up to 0.023") == 1 and "two-start fit" not in read("VALIDATION.md")
      and "the four-start constant fit itself (skewed t;" in read("VALIDATION.md"))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
