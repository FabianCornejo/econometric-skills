"""v2.12.30: run_manifest takes the numbers the user typed (values=), and cross_check says which routes make the
spread: the release's own checks. The functions are tested in tests/test_reporting.py (T4); this file holds what
belongs to the release: the version in its three places, SKILL.md unchanged (the file of v2.12.29, SHA-256), the
texts that the sessions of the measurement read (the action of no_source_file, the docstring lines) as they were
measured, the section of interpretation-rules.md and the CHANGELOG entry.
The measurement is in claude/medicoes-v2.12.30.md and claude/scripts/v21230 of the development repository.

Run from the repository root:  python3 tests/test_v21230.py
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def version(v):
    return tuple(int(x) for x in v.split("."))


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 30)
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.30 — ", 1)[1].split("\n## v2.12.29 — ", 1)[0] if "## v2.12.30 — " in cl else ""
check("version 2.12.30 or later in reporting.py and the marketplace; the v2.12.30 entry of the CHANGELOG exists, before "
      "v2.12.29's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 30) and version(mk["version"]) >= (2, 12, 30)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.30 — ") < cl.index("## v2.12.29 — "),
      (reporting.SKILL_VERSION, mk["version"], "@@" in entry))
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.30",
          lambda: mk["version"] == "2.12.30" and cl.split("\n## ", 2)[1].startswith("v2.12.30 — "))
else:
    print("SKIP the three places say 2.12.30: a later release is current")

skill = read("econometrics/SKILL.md")
SKILL_V21229 = "9bbbef4744252fec0bf22579a426003bd7c5c987000cfb224dc8d8b073707500"
if CURRENT:
    check("SKILL.md is the file of v2.12.29, byte for byte with LF line ends (no rule of section 4 changed)",
          lambda: hashlib.sha256(skill.encode("utf-8")).hexdigest() == SKILL_V21229)
else:
    print("SKIP SKILL.md is the file of v2.12.29: a later release is current")

src = inspect.getsource(reporting.run_manifest)
ACTION_END = ("(simulated=True when the data were simulated in the script; numbers the user typed go in values=, with no "
              "\"\n                              \"DataFrame)\"")
check("the action of no_source_file ends with the measured words, once", lambda: src.count(ACTION_END) == 1)
doc = reporting.run_manifest.__doc__
check("the run_manifest docstring names values= in its first sentence and in the Returns block (values key)",
      lambda: "numbers typed by the user in values=" in " ".join(doc.split()[:60])
      and '"values"         dict, name -> keys ["value", "sha256"]' in doc)
cdoc = " ".join(reporting.cross_check.__doc__.split())
check("the cross_check docstring asks for the headline number first and names the two new keys",
      lambda: "Pass the headline number first" in cdoc and '"spread_pair"' in cdoc and '"to_first"' in cdoc)

ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.30\n", 1)[1].split("\n## Rules added in v2.12.29\n", 1)[0] \
    if "## Rules added in v2.12.30\n" in ir else ""
check("interpretation-rules.md has the section of v2.12.30, right before v2.12.29's, with its three rules",
      lambda: sec != "" and all(sec.count(t) == 1 for t in ("**Numbers the user typed go in `values=`.**",
                                                            "**`data=` takes DataFrames only.**",
                                                            "**The spread of three or more routes is located.**")))
check("the rule 'Deliverables carry a run manifest' and the skeleton's comment name values=",
      lambda: "numbers the user typed in the request go in `values=`, with no DataFrame and no file, since v2.12.30" in ir
      and '#  values={"visits": 40, "conversions": 12} instead of data= and files=)' in ir)

# The texts whose numbers were checked against the logs of the measurement, pinned (SHA-256 with LF line ends), so that
# no sentence enters, leaves or changes a number unseen; and a list the two texts must both have (the pins do not say
# that they agree; the list does, for what is in it). The measured part of the entry ends where "- **Tests:**" starts.
MED_SHA = "d0ca8b607048a630c420514c0896631aba64da933bfeb0782cf4a8813c19e0d6"
SEC_SHA = "b8c526c8225f3e491eb368b2e6e61cfda9f515b46d65941b51095c545a45511d"
med = entry.split("- **Tests:**", 1)[0]
check("the measured part of the CHANGELOG entry is the text checked against the logs (SHA-256)",
      lambda: hashlib.sha256(med.encode("utf-8")).hexdigest() == MED_SHA)
check("the section of v2.12.30 in interpretation-rules.md is the text checked against the logs (SHA-256)",
      lambda: hashlib.sha256(sec.encode("utf-8")).hexdigest() == SEC_SHA)
COMMON = ("2.1.339", "claude-opus-5-5", "11 of 16", "4 of 4", "5 of 16 against 1 of 12", "2709 against 3230", "11.00",
          "11.18")
check("the entry and the reference both carry each figure of the common list",
      lambda: [c for c in COMMON if c not in med or c not in sec] == [])

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
