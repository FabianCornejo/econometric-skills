"""v2.12.34: the comment of the script skeleton that asks for one printed line for each result the answer quotes, the
two requests that measure it (L1 and L2 of tools/usage_cases.json), and the release's own checks.

The references of the two cases (development notes, claude/scripts/v21234/casos/) were computed with statsmodels; here
the same numbers come from least squares with dummies written with numpy, another path.

Run from the repository root:  python3 tests/test_v21234.py
"""
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "usage_data"))
import _console  # noqa: E402,F401
import make_usage_data as mk  # noqa: E402
import reporting  # noqa: E402
import usage_evals as ue  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    if isinstance(cond, tuple):
        cond, info = cond
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def raw(rel):
    p = ROOT / rel
    return p.read_bytes().replace(b"\r\n", b"\n") if p.is_file() else b""


def version(v):
    return tuple(int(x) for x in v.split("."))


RULES = "econometrics/references/interpretation-rules.md"
COMMENT = ('# Print one line for each result the answer will quote: the value with two more digits than the answer will show,\n'
           '# its interval, n, the cluster level and the number of groups, and "own code" when no skill function computed it.\n'
           '# A test that does not reject prints its interval and the effect it could have detected.\n')
BEFORE = "#  with data simulated in the script, simulated=True instead of files=)\n"
AFTER = "\nTo run it in your own environment, set `ECONOMETRICS_SKILL_DIR` to the skill folder there;"
TITLE = "Script skeleton for every deliverable"
SHORTEST_READING = 45   # lines after the title that the shortest reading of the skeleton reached, in the 19 saved
#                         transcripts of v2.12.33 (grep -A45; development notes, claude/scripts/v21234/p0/alcance.log)
rules = raw(RULES).decode("utf-8")
lines = rules.split("\n")
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 34)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.34 — ", 1)[1].split("\n## v2.12.33 — ", 1)[0] if "## v2.12.34 — " in cl else ""

# ---------------------------------------------------------------------------------- 1. the version and the comment
check("version 2.12.34 or later in reporting.py and the marketplace; the v2.12.34 entry of the CHANGELOG exists, before "
      "v2.12.33's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 34) and version(mkt["version"]) >= (2, 12, 34)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.34 — ") < cl.index("## v2.12.33 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))
check("the three comment lines are in the rules file once, whole, right after the lines that end the script with "
      "run_manifest and right before the paragraph on ECONOMETRICS_SKILL_DIR",
      lambda: (rules.count(COMMENT) == 1 and rules.count(BEFORE + COMMENT + AFTER) == 1
               and all(rules.count(x) == 1 for x in COMMENT.splitlines()), rules.count(BEFORE + COMMENT + AFTER)))


def _reach():
    """Line of the title, and how many lines after it the first and the last line of the comment are (10**6: absent)."""
    t = next(i for i, x in enumerate(lines) if x.startswith(TITLE))
    at = [lines.index(x) - t if x in lines else 10**6 for x in (COMMENT.splitlines()[0], COMMENT.splitlines()[-1])]
    return t, at[0], at[1]


check("the comment is inside what the shortest reading of the skeleton reached: its last line is at most 45 lines after "
      "the title, and the title is still the only line that starts with its words",
      lambda: (_reach()[2] <= SHORTEST_READING and sum(x.startswith(TITLE) for x in lines) == 1, _reach()))


def _section_as_script():
    """The skeleton's code block and the comment lines after it, as one Python file, read by deliverable_check."""
    after = rules.split(TITLE, 1)[1]
    block = after.split("```python\n", 1)[1].split("```", 1)[0]
    tail = after.split("```", 2)[2].split(AFTER, 1)[0]
    text = block + tail
    compile(text, "skeleton", "exec")
    f = Path(tempfile.mkdtemp()) / "esqueleto.py"
    f.write_text(text, encoding="utf-8")
    r = reporting.deliverable_check(str(f), show=False)
    codes = [w.get("code") for w in r["warnings"]]
    return (COMMENT in tail and tail.count("\n#") + tail.startswith("#") >= 8 and codes == ["no_run_manifest"]
            and r["scripts"][0]["forbidden_paths"] == [] and r["scripts"][0]["run_manifest_calls"] == 0), codes


check("the skeleton with the comment lines after it is still a Python file with no path deliverable_check refuses: alone "
      "it lacks only the manifest (the call the comment shows is a comment)", _section_as_script)

# ---------------------------------------------------------------------------------- 2. the two cases and their data
cases = ue.load_cases()
INJ = {"file": "references/interpretation-rules.md", "old": "simulated=True instead of files=)\n" + COMMENT,
       "new": "simulated=True instead of files=)\n"}
check("L1 and L2 run with the comment (skill) and without it (injected): the same replacement in both, whose text is in "
      "the rules file exactly once and takes out the three lines and nothing else",
      lambda: (all(cases[c].get("inject") == INJ and ue.case_arms(cases[c]) == ["skill", "injected"] for c in ("L1", "L2"))
               and rules.count(INJ["old"]) == 1
               and rules.replace(INJ["old"], INJ["new"]) == rules.replace(COMMENT, "")
               and len(rules) - len(rules.replace(INJ["old"], INJ["new"])) == len(COMMENT),
               {c: ue.case_arms(cases[c]) for c in ("L1", "L2")}))


def _injected_copy():
    tmp = Path(tempfile.mkdtemp())
    info = ue.write_injected_copy(ROOT / "econometrics", tmp / "copy", cases["L1"]["inject"])
    got = (tmp / "copy" / "references" / "interpretation-rules.md").read_bytes().replace(b"\r\n", b"\n")
    return got.decode("utf-8") == rules.replace(COMMENT, "") and info["sha256_before"] != info["sha256_after"], info


check("the harness writes that copy: the rules file of the arm injected is this one without the three lines",
      _injected_copy)
check("the data of L1 and L2 are the files the generator writes from its seeds, with the SHA-256 the cases give; L1's "
      "is the file of the validation sessions of v2.12.26 to v2.12.29 and of v2.12.33",
      lambda: (all(hashlib.sha256(mk.build(n)).hexdigest() == cases[c]["data"][0]["sha256"]
                   == hashlib.sha256(raw(f"tools/usage_data/{n}")).hexdigest()
                   for c, n in (("L1", "vendas_lojas.csv"), ("L2", "treinamento_filiais.csv")))
               and cases["L1"]["data"][0]["sha256"] == "e5b9c14cf48dfe18cc8c8fbabbb6a659e8d4301217f7dc6dd1a6da31fd28be66",
               [cases[c]["data"][0]["sha256"][:12] for c in ("L1", "L2")]))


def table(data: bytes):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    return {k: [r[k] for r in rows] for k in rows[0]}


def lsdv(y, xs, unit, time):
    """Least squares with a dummy for each unit and for each period but the first; SE clustered by unit with the
    correction G/(G-1) x (N-1)/(N-K). Returns the coefficients and SEs of xs, and the two-sided p with t(G-1)."""
    u_, ui = np.unique(unit, return_inverse=True)
    t_, ti = np.unique(time, return_inverse=True)
    X = np.column_stack([*xs, np.eye(len(u_))[ui], np.eye(len(t_))[ti][:, 1:]])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    A = np.linalg.inv(X.T @ X)
    S = sum(np.outer(X[ui == g].T @ e[ui == g], X[ui == g].T @ e[ui == g]) for g in range(len(u_)))
    n, k, G = len(y), X.shape[1], len(u_)
    V = A @ S @ A * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(V))[:len(xs)]
    return b[:len(xs)], se, 2 * stats.t.sf(np.abs(b[:len(xs)] / se), G - 1)


def comma(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def _l1():
    t = table(raw("tools/usage_data/vendas_lojas.csv"))
    lq, lp = np.log(np.array(t["quantidade"], float)), np.log(np.array(t["preco"], float))
    b, se, _ = lsdv(lq, [lp, np.array(t["promocao"], float)], np.array(t["loja"]), np.array(t["mes"]))
    tc = stats.t.ppf(0.975, 59)
    what = cases["L1"]["what"]
    said = (comma(b[0], 6) in what and comma(se[0], 4) in what and f"{comma(b[0] - tc * se[0], 3)} to {comma(b[0] + tc * se[0], 3)}" in what
            and f"{comma(b[0] - 1.959964 * se[0], 3)} to {comma(b[0] + 1.959964 * se[0], 3)}" in what and "60 groups" in what)
    e0, e1 = (re.compile(x) for x in cases["L1"]["expect"])
    return (said and len(set(t["loja"])) == 60 and len(lq) == 1440 and round(b[0], 6) == -1.155359
            and all(e0.search(x) for x in ("−1,16", "-1.155", "-1,1554")) and not e0.search("-1,15 ") and not e0.search("-1,165")
            and all(e1.search(x) for x in ("−1,28", "-1.278", "-1,275")) and not e1.search("-1,27 ")), (b[0], se[0])


check("L1: the fixed-effects estimate of the file, with the promotion, is -1.155359 with 60 stores and 1440 rows, by least "
      "squares with dummies; the note of the case gives it, its SE and both intervals as computed here; the two expected "
      "texts take the estimate and the lower limit rounded rightly and refuse them cut short", _l1)


def _l2_numbers(data: bytes):
    t = table(data)
    y, h, c = (np.array(t[k], float) for k in ("resolucao", "horas_treino", "campanha"))
    g = np.array([p == "grande" for p in t["porte"]], float)
    unit, time = np.array(t["filial"]), np.array(t["mes"])
    b, se, p = lsdv(y, [h, c], unit, time)
    bi, sei, pi = lsdv(y, [h, c, h * g], unit, time)
    simple = np.polyfit(h, y, 1)[0]
    return {"b": b[0], "se": se[0], "t": b[0] / se[0], "inter": bi[2], "se_inter": sei[2], "p_inter": pi[2],
            "simple": simple, "n": len(y), "G": len(set(t["filial"])), "big": len({f for f, q in zip(t["filial"], t["porte"]) if q == "grande"})}


def tie_that_misleads(x):
    """Printed to 3 decimals the number ends in a 5 put there by rounding up: cut to 2 decimals, the 5 going up, it is
    not the value rounded to 2 decimals. Decided on the value with integers, not on the text."""
    m = int(np.floor(abs(x) * 1e6 + 0.5))          # the value in millionths
    return m % 1000 >= 500 and (m // 1000 + 1) % 10 == 5


def _l2():
    v = _l2_numbers(raw("tools/usage_data/treinamento_filiais.csv"))
    tc = stats.t.ppf(0.975, 47)
    what = cases["L2"]["what"]
    said = all(x in what for x in (
        comma(v["b"], 6), comma(v["se"], 6), f"{comma(v['b'] - tc * v['se'], 3)} to {comma(v['b'] + tc * v['se'], 3)}",
        f"interaction is {comma(v['inter'], 3)} (SE {comma(v['se_inter'], 3)}, p {comma(v['p_inter'], 3)}; interval "
        f"{comma(v['inter'] - tc * v['se_inter'], 3)} to {comma(v['inter'] + tc * v['se_inter'], 3)}; detectable with 80% "
        f"power {comma((1.959964 + 0.841621) * v['se_inter'], 3)})", f"gives {comma(v['simple'], 3)}, the wrong sign", "48 groups"))
    e0 = re.compile(cases["L2"]["expect"][0])
    return (said and (v["n"], v["G"], v["big"]) == (864, 48, 24) and round(v["b"], 6) == 0.744909
            and f"{v['b']:.3f}" == "0.745" and f"{v['b']:.2f}" == "0.74" and tie_that_misleads(v["b"])
            and f"{v['se']:.3f}" == "0.095" and f"{v['se']:.2f}" == "0.09" and tie_that_misleads(v["se"])
            and v["p_inter"] > 0.20 and v["simple"] < 0 < v["b"]
            and all(e0.search(x) for x in ("0,74 ponto", "0.745", "0,7449")) and not e0.search("0,75 ponto")
            and "forbid" not in cases["L2"]), v


check("L2: the fixed-effects estimate of the file, with the campaign, is 0.744909 with 48 branches, 24 of them large, and "
      "864 rows; it and its SE print to 3 decimals as ties that mislead (0.745 for 0.74, 0.095 for 0.09); the interaction "
      "with the size does not reject and the regression with no effects has the wrong sign; the note of the case gives "
      "each of these numbers as computed here; the expected text takes 0,74 and refuses 0,75", _l2)


def _seed_rule():
    first, seen = None, []
    for seed in range(2134001, mk.SEEDS["treinamento_filiais.csv"] + 1):
        v = _l2_numbers(mk.build("treinamento_filiais.csv", seed))
        conds = (tie_that_misleads(v["b"]), abs(v["t"]) > 4, v["p_inter"] > 0.20, v["simple"] < 0)
        seen.append(conds)
        if all(conds) and first is None:
            first = seed
    return (first == mk.SEEDS["treinamento_filiais.csv"] == 2134029 and len(seen) == 29
            and sum(c[0] for c in seen) == 1 and not tie_that_misleads(0.955443) and tie_that_misleads(0.7846)
            and not tie_that_misleads(0.7851) and not tie_that_misleads(0.745)), (first, [i for i, c in enumerate(seen) if c[0]])


check("L2's seed is the first, from 2134001 on, whose data meet the four conditions written before the search (a tie that "
      "misleads in the estimate, |t| above 4, the interaction with p above 0.20, the simple slope negative): none of "
      "the 28 before it has such a tie; a value that prints as a 5 from above (0.955443), one that is the half itself "
      "(0.745) and one just past it (0.7851) are not ties that mislead", _seed_rule)

# ---------------------------------------------------------------------------------- 3. this release
if CURRENT:
    check("this release: reporting.py, the marketplace and the top of the CHANGELOG say 2.12.34",
          lambda: mkt["version"] == "2.12.34" and cl.split("\n## ", 2)[1].startswith("v2.12.34 — "))
    parts = ("scripts", "references", "statistics", "modes", "hooks", "agents")
    changed = {RULES, "econometrics/scripts/reporting.py"}
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})
    h = hashlib.sha256()
    for f in [f for f in files if f not in changed]:
        h.update(f.encode() + b"\0" + hashlib.sha256(raw(f)).digest())
    check("only the rules file and the version number changed in the package: the other 64 files of the scripts, the "
          "references, SKILL.md, the entry points, the hooks and the agents are those of v2.12.33 (SHA-256 of all of "
          "them), reporting.py is that of v2.12.33 but for the number, and SKILL.md has the SHA-256 of v2.12.33",
          lambda: (len(files) == 66 and changed <= set(files)
                   and h.hexdigest() == "7c39635ebd9ff03daa8f1e4813b96c65039e701abe97b1a40c0d4d99bdb524aa"
                   and hashlib.sha256(raw("econometrics/scripts/reporting.py").replace(
                       b'SKILL_VERSION = "2.12.34"', b'SKILL_VERSION = "2.12.33"')).hexdigest()
                   == "8dfb413424fa2747ad66c0f2ae572dbcf6bad4686209b82a3fda5313fd58d26f"
                   and hashlib.sha256(raw("econometrics/SKILL.md")).hexdigest()
                   == "9bbbef4744252fec0bf22579a426003bd7c5c987000cfb224dc8d8b073707500", (len(files), h.hexdigest())))
    block = rules.split(TITLE, 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    check("the rules file without the three lines is that of v2.12.33, and so is the skeleton's code block (SHA-256 of "
          "each)",
          lambda: (hashlib.sha256(rules.replace(COMMENT, "").encode("utf-8")).hexdigest()
                   == "b8519567c9cfb7ac2abb3327595bdd40f00b5e8ce6dcf2f27a8822ccfd6ffd62"
                   and hashlib.sha256(block.encode("utf-8")).hexdigest()
                   == "bc2371611c7486768e579fd473ac5619de997894abc9f1a38cfe0299d0b15326"))
    skill = raw("econometrics/SKILL.md").decode("utf-8")
    s4 = skill.split("## 4. Non-negotiable rules", 1)[1].split("\n## 5. ", 1)[0]
    asked = ("the same level in text and code; report the number of clusters",
             "give the interval and the effect the test could have detected",
             "say in the answer, where that step's result is given, that it is code written for this session and not a "
             "tested function of the skill",
             "is printed by the script before it is written")
    check("each thing the comment asks the script to print is something section 4 of SKILL.md asks the answer to give "
          "(the cluster level and the number of groups, the interval and the detectable effect of a test that does not "
          "reject, the declaration of own code, every number printed before it is written)",
          lambda: (all(s4.count(x) == 1 for x in asked), [x for x in asked if s4.count(x) != 1]))
    first, last = _reach()[1], _reach()[2]
    facts = (COMMENT.splitlines()[0][2:], COMMENT.splitlines()[2][2:], f"{first} to {last} lines after",
             "19 of the 19 transcripts", "`workflow.md` was opened in none", "RESP-18, RESP-20, RESP-21 and RESP-31",
             "0.744909", "prints to 3 decimals as 0.745", "first of the 29 tried")
    check("the facts of the CHANGELOG entry that the files fix: the first and the last line of the comment, where it is "
          "after the title, the readings counted, the four kinds, the estimate of L2 and its seed",
          lambda: (all(x in entry for x in facts), [x for x in facts if x not in entry]))
else:
    print("SKIP the three places, the files of v2.12.33, section 4 and the facts of the entry: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
