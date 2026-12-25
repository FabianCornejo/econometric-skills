"""v2.12.30: run_manifest records numbers with no file behind them (values=), and cross_check says which routes make
the spread: the release's own checks. The functions are tested in tests/test_reporting.py (T4); this file holds what
belongs to the release: the version in its three places; decision D after the review r1, that is SKILL.md and
interpretation-rules.md unchanged (the files of v2.12.29, SHA-256) and the action of no_source_file as in v2.12.29;
the docstrings; and the measured part of the CHANGELOG entry.
The measurement is in claude/medicoes-v2.12.30.md and claude/scripts/v21230 of the development repository.

Run from the repository root:  python3 tests/test_v21230.py
"""
import hashlib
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

# Decision D after the review r1 (claude/medicoes-v2.12.30.md): the code goes in, the measured sentence that told the
# session to put typed numbers in values= does not. The texts a session is told to follow are those of v2.12.29.
import pandas as pd  # noqa: E402
act = reporting.run_manifest(data={"c": pd.DataFrame({"x": [1]})}, show=False)["warnings"]
check("the action of no_source_file, as a session reads it, is the one of v2.12.29, word for word (r1 S3-7: the "
      "returned action, not the source text)",
      lambda: [w["code"] for w in act] == ["no_source_file"]
      and act[0]["action"] == "pass the file(s) the data were read from, files=[DATA_FILE], so the raw input can be "
      "checked (simulated=True when the data were simulated in the script)", act)
IR_V21229 = "b8519567c9cfb7ac2abb3327595bdd40f00b5e8ce6dcf2f27a8822ccfd6ffd62"
ir = read("econometrics/references/interpretation-rules.md")
if CURRENT:
    check("interpretation-rules.md is the file of v2.12.29, byte for byte with LF line ends (decision D)",
          lambda: hashlib.sha256(ir.encode("utf-8")).hexdigest() == IR_V21229)
else:
    print("SKIP interpretation-rules.md is the file of v2.12.29: a later release is current")
doc = " ".join(reporting.run_manifest.__doc__.split())
check("the run_manifest docstring documents values= (first sentence, Returns entry, type kept) and does not tell a "
      "session to put typed numbers there (the measured sentence of the copy is absent)",
      lambda: "numbers passed in values=" in " ".join(doc.split()[:60])
      and '"values" dict, name -> keys ["value", "sha256"]' in doc and "12 and 12.0 have different hashes" in doc
      and "Numbers the user typed" not in doc and "go in values=" not in doc)
cdoc = " ".join(reporting.cross_check.__doc__.split())
check("the cross_check docstring asks for the headline number first and names the two new keys",
      lambda: "Pass the headline number first" in cdoc and '"spread_pair"' in cdoc and '"to_first"' in cdoc)

# The measured part of the entry (up to "- **Tests:**"), its numbers checked against the logs, pinned by SHA-256 with LF
# line ends, so that no sentence enters, leaves or changes a number unseen; and the figures it must carry.
MED_SHA = "95d4e03585726006f849337ee085e791d78d65ff8a65f49a6763d005fb8ee41b"
med = entry.split("- **Tests:**", 1)[0]
check("the measured part of the CHANGELOG entry is the text checked against the logs (SHA-256)",
      lambda: hashlib.sha256(med.encode("utf-8")).hexdigest() == MED_SHA, hashlib.sha256(med.encode("utf-8")).hexdigest())
COMMON = ("2.1.339", "claude-opus-5-5", "11 of 16", "4 of 4", "5 of 16 against 1 of 12", "2709 against 3230",
          "11.55 against 11.18", "11.36 against 10.73", "p = 0.0438", "the code only", "not measured")
check("the measured part of the entry carries each figure of the list, and not the numbers first published (11.00)",
      lambda: [c for c in COMMON if c not in med] == [] and "11.00 items without the change and 11.18 with it" in med
      and "found the same content" not in med)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
