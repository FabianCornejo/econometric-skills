"""v2.12.31: the licence, the third-party notice and the version: the release's own checks. The harness is tested in
tests/test_usage_evals.py and the downloads in tests/test_data_files.py.

Run from the repository root:  python3 tests/test_v21231.py
"""
import hashlib
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import routing_evals  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def raw(rel):
    p = ROOT / rel
    return p.read_bytes().replace(b"\r\n", b"\n") if p.is_file() else b""


def read(rel):
    return raw(rel).decode("utf-8")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def version(v):
    return tuple(int(x) for x in v.split("."))


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 31)
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.31 — ", 1)[1].split("\n## v2.12.30 — ", 1)[0] if "## v2.12.31 — " in cl else ""
check("version 2.12.31 or later in reporting.py and the marketplace; the v2.12.31 entry of the CHANGELOG exists, before "
      "v2.12.30's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 31) and version(mk["version"]) >= (2, 12, 31)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.31 — ") < cl.index("## v2.12.30 — "),
      (reporting.SKILL_VERSION, mk["version"], "@@" in entry))

# what the packaged skill does is what it did in v2.12.30: every file of these folders, but for the version number
PARTS = ("scripts", "references", "statistics", "modes", "hooks", "agents")
files = sorted([p.relative_to(ROOT).as_posix() for d in PARTS for p in (ROOT / "econometrics" / d).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts] + ["econometrics/SKILL.md"])
h = hashlib.sha256()
for f in files:
    h.update(f.encode() + b"\0" + hashlib.sha256(re.sub(rb'SKILL_VERSION = "[\d.]+"', b'SKILL_VERSION = "@"', raw(f))).digest())
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.31",
          lambda: mk["version"] == "2.12.31" and cl.split("\n## ", 2)[1].startswith("v2.12.31 — "))
    check("no function, reference or instruction changed: the 65 files of the scripts, the references, SKILL.md, the entry "
          "points, the hooks and the agents are those of v2.12.30, but for the version number (SHA-256 of all of them)",
          len(files) == 65 and h.hexdigest() == "acd981067cbeca6e28d804c43fe7ebfb734089af7e48b0eb74fe8152ec1f6b84",
          (len(files), h.hexdigest()))
    check("LICENSE is the official text of the PolyForm Strict License 1.0.0, unchanged (the file at "
          "polyformproject.org/licenses/strict/1.0.0.txt, SHA-256 of 26 December 2026)",
          sha(raw("LICENSE")) == "e2361f52ad5be22b937a6e983c824a534c5cffa454b6c34af2f8ce0c2cdf7c1a", sha(raw("LICENSE")))
    check("the marketplace names that licence", mk["license"] == "LicenseRef-PolyForm-Strict-1.0.0", mk["license"])
else:
    print("SKIP the three places, the files of v2.12.30, the text of the licence and its name: a later release is current")

notices = read("THIRD_PARTY_NOTICES.md")
MIT = notices.split("```\n")[1] if notices.count("```\n") == 2 else ""
check("THIRD_PARTY_NOTICES.md names HonestDiD, its source, its version and the file that adapts it, and has the MIT licence "
      "of the package in full, with its copyright line (SHA-256 of the text of its LICENSE.md)",
      lambda: all(x in notices for x in ("HonestDiD", "https://github.com/asheshrambachan/HonestDiD", "0.2.8",
                                         "scripts/did_sensitivity.py"))
      and "Copyright (c) 2023 HonestDiD authors" in MIT
      and sha(MIT.encode("utf-8")) == "b078399db100ae6c110a56c6a08fad7d8e4a2ddba9a766bd69e2ba7ef7dc9dd6", sha(MIT.encode("utf-8")))
adapted = {m.lower() for f in files if f.endswith(".py") for m in re.findall(r"adapted from (\w+)", read(f))} - {"it"}
check("every package a script says it is adapted from has its notice (today: HonestDiD)",
      "honestdid" in adapted and all(a in notices.lower() for a in adapted), adapted)
same = {"LICENSE.txt": raw("LICENSE"), "THIRD_PARTY_NOTICES.md": raw("THIRD_PARTY_NOTICES.md")}
check("the two files are in econometrics/ too, the same bytes as at the root",
      all(b and raw("econometrics/" + n) == b for n, b in same.items()))
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    packed = {n: z.read("econometrics/" + n).replace(b"\r\n", b"\n") if "econometrics/" + n in z.namelist() else b"" for n in same}
check("  ... in dist/econometrics.skill", packed == same, {n: len(b) for n, b in packed.items()})
with tempfile.TemporaryDirectory() as t:
    routing_evals.write_plugin_copy(Path(t) / "p")
    copied = {n: (Path(t) / "p" / n).read_bytes().replace(b"\r\n", b"\n") if (Path(t) / "p" / n).is_file() else b"" for n in same}
check("  ... and in a copy of the plugin (what an installation has)", copied == same, {n: len(b) for n, b in copied.items()})

says_mit = re.compile(r"MIT\s+(?:#\s*)?repository|repository is MIT|\[MIT\]\(LICENSE\)|\"license\": \"MIT\"")
texts = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".ipynb", ".R", ".yml", ".json", ".txt", ".sh")
         and not {".git", "__pycache__", ".cache", "routing-results"} & set(p.relative_to(ROOT).parts)
         and p.name not in ("CHANGELOG.md", Path(__file__).name)]
left = [p.relative_to(ROOT).as_posix() for p in texts if says_mit.search(p.read_text(encoding="utf-8", errors="replace"))]
check("no text outside the CHANGELOG calls this repository MIT (the pattern sees the five forms v2.12.30 had)",
      left == [] and len(texts) > 200 and all(says_mit.search(x) for x in (
          "out of this MIT repository)", "to keep this MIT\n# repository clean", "and this repository is MIT: only",
          "[MIT](LICENSE) — free to use", '"license": "MIT"')), (left, len(texts)))
rd = read("README.md")
lic = rd.split("\n## License\n", 1)[-1]
check("the README: the licence by its name with a link, noncommercial, versions up to v2.12.30 under MIT, the notice; it no "
      "longer invites to fork or says that commercial use is free",
      lambda: "[PolyForm Strict License 1.0.0](LICENSE)" in lic and "noncommercial" in lic and "up to v2.12.30" in lic
      and "[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)" in lic and "Fork the repository" not in rd
      and "including commercially" not in rd and "open for use" not in rd, lic[:400])

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
