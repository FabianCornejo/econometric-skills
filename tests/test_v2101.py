"""v2.10.1: the curvature test of the pre-trend with few clusters. The numbers of the fix are tested in
tests/test_did_sensitivity.py, section (m) (rule T4: tests by module); this file holds the checks of the release:

- SKILL.md is unchanged (byte for byte the v2.10.0 file): no routing run;
- the revised v2.10.0 rule on the empty identified set and step 4 of causal-inference.md §6.3 name the F reference,
  n_clusters and the low power, and quote the same sizes as the CHANGELOG;
- version, CHANGELOG, VALIDATION.md row.

Run from the repository root:  python3 tests/test_v2101.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import did_sensitivity as ds  # noqa: E402
import reporting  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. SKILL.md unchanged
SKILL_V2100 = "503b3225a1e4ed1dbc76440ba3832b00798dfbbabde8c3229ef1e96c0ac2627c"   # git show v2.10.0:econometrics/SKILL.md
# v2.11.0: later releases change SKILL.md; undo their documented pairs (tests/skillmd_changes.py) instead of re-pinning
# the hash (lesson of v2.5.1), so this keeps proving that v2.10.1 itself left SKILL.md as it was in v2.10.0
import skillmd_changes as SC  # noqa: E402
sk_text, sk_bad = SC.undo_since((ROOT / "econometrics" / "SKILL.md").read_bytes().replace(b"\r\n", b"\n").decode("utf-8"),
                                "SKILL.md", "2.10.1")
sk = sk_text.encode("utf-8")
check("SKILL.md is the v2.10.0 file byte for byte (CRLF read as LF) once later releases' documented pairs are undone: "
      "no routing run needed in v2.10.1", not sk_bad and hashlib.sha256(sk).hexdigest() == SKILL_V2100,
      (sk_bad, hashlib.sha256(sk).hexdigest()))

# ------------------------------------------------------------------ 2. texts
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.10.0", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.10.0" in ir else ""
rule = next((l_ for l_ in sec.splitlines() if "empty identified set" in l_), "")
check("the v2.10.0 rule on the empty identified set is marked as revised: the curvature test is indicative only, "
      "nothing about the pre-trend's shape, do not discard the linear extrapolation; its reference, cut and floor; "
      "why it over-rejects and that it has little power",
      all(w in rule for w in ("Revised in v2.10.1", "indicative", "neither that it bends nor that it is linear",
                              "do not discard the linear extrapolation", "F(q, n − q)", "n_clusters=", "4 times",
                              "below 3", "pre_support", "over-rejects", "level the treatment is assigned at",
                              "little power")), rule[-400:])
ci = read("econometrics/references/causal-inference.md")
s63 = ci.split("### 6.3", 1)[1].split("\n## 7.", 1)[0] if "### 6.3" in ci else ""
step4 = next((l_ for l_ in s63.splitlines() if l_.startswith("4. **Read the identified set**")), "")
check("causal-inference.md §6.3 step 4: indicative only, Hotelling's F, n_clusters, the support cut and floor, the "
      "reasons it over-rejects, the low power, nothing about the shape",
      all(w in step4 for w in ("indicative", "never as a finding", "Hotelling", "F(q, n − q)", "n_clusters=", "4 times",
                               "below 3", 'res["dynamic_support"]', "level the treatment is assigned at",
                               "little power", "Say nothing about the shape")), step4[-500:])

# ------------------------------------------------------------------ 3. version, CHANGELOG, VALIDATION
cl = read("CHANGELOG.md")
heads = re.findall(r"^## v(\d+(?:\.\d+)+) — ", cl, re.M)
check("CHANGELOG has a v2.10.1 entry right before v2.10.0's", "2.10.1" in heads and "2.10.0" in heads
      and heads.index("2.10.1") + 1 == heads.index("2.10.0"), heads[:3])
e = cl.split("## v2.10.1 — ", 1)[1].split("\n## v", 1)[0] if "## v2.10.1 — " in cl else ""
check("the v2.10.1 entry names the cause, the fix, both functions and the tests, with no placeholder left",
      all(w in e for w in ("honest_did_from", "n_clusters", "Hotelling", "F(q, n − q)", "52%", "4.3%",
                           "test_did_sensitivity.py", "SKILL.md")) and "PLACEHOLDER" not in e, e[-300:])
# the sizes quoted in the rule, §6.3 and the CHANGELOG are the same (from the 1000 panels of the measurement)
check("the sizes quoted agree: 52% (chi2, 12 clusters) in the rule, §6.3 and the CHANGELOG; up to 76% in the three; "
      "4.3% (F) in the CHANGELOG",
      "52% at 5% with the χ² and 12 clusters" in rule and "52% with 12 clusters" in step4
      and "52% of the time" in e and all("76%" in t_ for t_ in (rule, step4, e)) and "4.3% in 1000 panels" in e)
check("§6.3 step 4 no longer says the output warns when the curvature test rejects (review r3 S1), and the rule, "
      "§6.3 and the notice attribute the over-rejection after the cut to a covariance clustered below the level of "
      "treatment (55% to 76.5%), with the power range (5% to 41%)",
      "warns only then" not in step4 and "only when the Wald test" not in step4
      and all("55%" in t_ and "76.5%" in t_ for t_ in (rule, step4, read("econometrics/scripts/did_sensitivity.py")))
      and all("41%" in t_ for t_ in (rule, step4)), step4[:300])
check("the CHANGELOG reports the decision (always a notice, indicative only), the reviews' designs, dynamic_support "
      "and the held-out check",
      all(w in e for w in ("always a notice", "indicative only", "76.5%", "55%", "dynamic_support",
                           "not used to choose the 4", "140 configurations")), e[:300])
mk = json.loads(read(".claude-plugin/marketplace.json"))
vers = {p.get("version") for p in mk.get("plugins", [])}
check("SKILL_VERSION is 2.10.1 or later and equals the marketplace's version",
      tuple(int(x) for x in reporting.SKILL_VERSION.split(".")) >= (2, 10, 1) and vers == {reporting.SKILL_VERSION},
      (reporting.SKILL_VERSION, vers))
val = read("VALIDATION.md")
row = next((l_ for l_ in val.splitlines() if l_.startswith("| `did_sensitivity.honest_did` |")), "")
check("VALIDATION.md: the honest_did row (level A) records the curvature test's reference and its size",
      "| A |" in row and "curvature test (v2.10.1)" in row and "4.3%" in row and "(m1) Hotelling reference" in row,
      row[-300:])
# ------------------------------------------------------------------ 4. documentation of the API
doc = ds.honest_did.__doc__
check("honest_did documents n_clusters, and the Returns block (with the new used keys) still ends within the first "
      "2500 characters (lesson of v2.7.3)", "n_clusters :" in doc and '"n_clusters"' in doc[:doc.index("Example")]
      and '"p_chi2", "reference", "n"' in doc and doc.index("Example (r = the result)") < 2500, doc.index("Example"))
check("honest_did_from documents where n_clusters comes from and the new used key",
      "n_clusters (v2.10.1)" in ds.honest_did_from.__doc__ and "n_clusters_from" in ds.honest_did_from.__doc__)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
