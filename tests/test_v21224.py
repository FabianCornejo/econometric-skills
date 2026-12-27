"""v2.12.24: the usage evals run in arms (with the plugin, without it, with one line of a copy changed), check each
session's isolation, and separate what a grader can count from what has to be read by hand: the release's own checks.

The harness is tested in tests/test_usage_evals.py. This file holds what belongs to the release: the version in its
three places, the CHANGELOG entry with each measured number once (the measurements are in claude/medicoes-v2.12.24.md
and claude/scripts/v21224 of the development repository), the protocol in evals/README.md and the README, the cases
and their data, and that nothing of the skill itself changed but the version (SKILL.md is the file of v2.12.18 to
v2.12.23).

Run from the repository root:  python3 tests/test_v21224.py
"""
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import usage_evals as ue  # noqa: E402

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
    return (ROOT / rel).read_text(encoding="utf-8")


def flat(text):
    return " ".join((text or "").split())


def missing(text, words, n=1):
    return [w for w in words if text.count(w) != n]


def version(v):
    return tuple(int(x) for x in v.split("."))


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.24 — ", 1)[1].split("\n## v2.12.23 — ", 1)[0] if "## v2.12.24 — " in cl else ""
check("version 2.12.24 or later in reporting.py and the marketplace; the v2.12.24 entry of the CHANGELOG exists, before "
      "v2.12.23's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 24) and version(mk["version"]) >= (2, 12, 24)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.24 — ") < cl.index("## v2.12.23 — "),
      (reporting.SKILL_VERSION, mk["version"]))
_cw = ("in 35 of 35 sessions", "missed 1 of 6", "37 of 38", "imported the installed plugin",
       "33 sessions, all 33 valid", "0 of 9", "2 of 15 sessions with the skill and 13 of 15 without it",
       "at least 5 or 6 of 15 sessions with the skill (one is doubtful) against 14 of 15 without it",
       "6 or 7 of 15 and p = 0.0078 or 0.0156",
       "9 or 8 discordant pairs, all of them with the computation only in the arm without the plugin",
       "p = 0.003906 or 0.007813", "11 discordant pairs and p = 0.0009766", "15 of 15 in both arms",
       "0 of 3 sessions with the skill", "0 of 3 answers with the skill said", "0.25")
check("the CHANGELOG entry has each measured number once: the graders on the old transcripts, the defect of the "
      "harness the first paid sessions showed, the round and its two decision rules, and what was read by hand",
      missing(flat(entry), _cw) == [], missing(flat(entry), _cw))
check("the entry says what the release does not show: the readings by hand are not blind to the arm, one case alone "
      "cannot show a difference, the count over the flagged numbers alone is biased between arms, nothing of the "
      "skill's functions or rules changed, and the auditor layer is a pointer",
      missing(flat(entry), ("not blind to the arm", "a case alone cannot give a p-value below 0.25",
                            "That count is biased between arms",
                            "No function of the skill and no rule of `SKILL.md` changed",
                            "is a pointer, not a verdict")) == [], flat(entry)[:200])
_ev, _rd = flat(read("evals/README.md")), flat(read("README.md"))
check("evals/README.md has the protocol: the three arms, what makes a session valid, the grades and how far each "
      "goes, the flags that are never rates, and that the result of a round is the reading by hand; the README names "
      "the arms and points to it",
      missing(_ev, ("## Usage evals with arms (`tools/usage_evals.py`, since v2.12.24)",
                    "A session that is not valid is recorded with the reason, run again once, and left out of every rate",
                    "It is a pointer, not a verdict",
                    "`relay`, `own` and `unconv` are flags of presence for the reader, never rates",
                    "The result of a round is the reading by hand of the answers, by rules written before the sessions "
                    "run")) == []
      and missing(_rd, ("Since v2.12.24 a round has arms (`--arms skill none injected`)",
                        "The protocol and what the graders cannot see are in `evals/README.md`")) == [],
      (missing(_ev, ("It is a pointer, not a verdict",)), _rd.count("Since v2.12.24")))
def refuses(key):
    try:
        ue.compare(ROOT / "tests", key=key)
    except SystemExit as e:
        return "flag of presence" in str(e)
    except Exception:  # noqa: BLE001
        return False
    return False


check("the code agrees with the protocol: three arms; relay, own and unconv are flags and none of them is a rate; "
      "compare refuses each of the three as a grade",
      lambda: ue.ARMS == ("skill", "none", "injected") and ue.FLAGS == ["relay", "own", "unconv"]
      and not set(ue.FLAGS) & set(ue.KEYS) and version(ue.GRADER) >= (2, 12, 24) and all(refuses(k) for k in ue.FLAGS))
cases = ue.load_cases(ROOT / "tools" / "usage_cases.json")
check("the cases of the round: E1 to E4 and P1 to P3 (later versions may add cases); E4 runs only in the arm injected, "
      "and its change is one line of scripts/volatility.py that occurs exactly once there; every other E and P case runs "
      "with and without the plugin (R1 and R2, v2.12.33, compare skill and injected)",
      lambda: {"E1", "E2", "E3", "E4", "P1", "P2", "P3"} <= set(cases)
      and ue.case_arms(cases["E4"]) == ["injected"] and cases["E4"]["inject"]["file"] == "scripts/volatility.py"
      and read("econometrics/scripts/volatility.py").count(cases["E4"]["inject"]["old"]) == 1
      and all(ue.case_arms(cases[c]) == ["skill", "none"] for c in cases if c[0] in "EP" and c != "E4")
      and all(ue.case_arms(cases[c]) == ["skill", "injected"] for c in ("R1", "R2")),
      {c: ue.case_arms(cases[c]) for c in cases})
gen = subprocess.run([sys.executable, str(ROOT / "tools" / "usage_data" / "make_usage_data.py"), "--check"],
                     capture_output=True, text=True)
check("the data of the cases: the files (four in v2.12.24) are the ones the generator writes from its seeds (--check), and each "
      "case's SHA-256 is the one of its file on disk, with line ends as LF (computed here, not by the harness)",
      lambda: gen.returncode == 0
      and all(hashlib.sha256((ROOT / "tools" / d["source"]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              == d["sha256"] for c in cases.values() for d in c.get("data", []))
      and sum(len(c.get("data", [])) for c in cases.values()) >= 4, gen.stdout[-300:] + gen.stderr[-300:])
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if version(reporting.SKILL_VERSION) == (2, 12, 24):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          lambda: _m.group(1) == _rc.group(1) == _md.group(1)
          and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
          (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1)))
else:
    print("SKIP the count of checks: it holds only while 2.12.24 is the current version")
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    names = z.namelist()
check("the harness, its cases and its data are not in the package",
      not [n for n in names if "usage_" in n or "answer_audit" in n or n.startswith("tools/")], names[:5])
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if version(reporting.SKILL_VERSION) == (2, 12, 24):
    check("SKILL.md is the file of v2.12.18 to v2.12.23 (SHA-256 with line ends normalized): no rule changed and "
          "there was no routing round",
          _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.24 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
