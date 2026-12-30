"""v2.12.34: a comment of the script skeleton was measured and not adopted, so the package is that of v2.12.33 but for
the version number; the usage harness gets the two requests of the measure (L1 and L2 of tools/usage_cases.json).

The references of the two requests (development notes, claude/scripts/v21234/casos/) were computed with statsmodels;
here the same numbers come from least squares with dummies written with numpy, another path. The check of the injected
copy in a file with CRLF line ends is in tests/test_usage_evals.py.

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
import inference  # noqa: E402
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
# the three lines that were measured, as they stood after the script skeleton in the arm with the comment
MEASURED = ('# Print one line for each result the answer will quote: the value with two more digits than the answer will show,',
            '# its interval, n, the cluster level and the number of groups, and "own code" when no skill function computed it.',
            '# A test that does not reject prints its interval and the effect it could have detected.')
TITLE = "Script skeleton for every deliverable"
AFTER = "\nTo run it in your own environment, set `ECONOMETRICS_SKILL_DIR` to the skill folder there;"
rules = raw(RULES).decode("utf-8")
CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 34)
mkt = json.loads(raw(".claude-plugin/marketplace.json"))["plugins"][0]
cl = raw("CHANGELOG.md").decode("utf-8")
entry = cl.split("## v2.12.34 — ", 1)[1].split("\n## v2.12.33 — ", 1)[0] if "## v2.12.34 — " in cl else ""

# ---------------------------------------------------------------------------------- 1. the version and the skeleton
check("version 2.12.34 or later in reporting.py and the marketplace; the v2.12.34 entry of the CHANGELOG exists, before "
      "v2.12.33's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 34) and version(mkt["version"]) >= (2, 12, 34)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.34 — ") < cl.index("## v2.12.33 — "),
               (reporting.SKILL_VERSION, mkt["version"], "@@" in entry)))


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
    return (AFTER in after and "run_manifest" in tail and all(x.startswith("#") for x in tail.strip().split("\n"))
            and codes == ["no_run_manifest"] and r["scripts"][0]["forbidden_paths"] == []
            and r["scripts"][0]["run_manifest_calls"] == 0), codes


check("the script skeleton and the comment lines after it are a Python file with no path deliverable_check refuses: "
      "alone it lacks only the manifest (the call the comment shows is a comment)", _section_as_script)

# ---------------------------------------------------------------------------------- 2. the two requests and their data
cases = ue.load_cases()
check("L1 and L2 run with the plugin, and without it or, when they replace a text (since v2.12.36), in the arm injected; what "
      "they replace is not the comment of this version, which is not in the package; both are marked as requests with own code",
      lambda: (all(ue.case_arms(cases[c]) == ["skill", "injected" if "inject" in cases[c] else "none"] and cases[c].get("own_method") is True
                   and not any(x in json.dumps(cases[c].get("inject", {}), ensure_ascii=False) for x in ("Print one line for each result", "A test that does not reject prints"))
                   for c in ("L1", "L2")), {c: (ue.case_arms(cases[c]), "inject" in cases[c]) for c in ("L1", "L2")}))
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
            and all(e1.search(x) for x in ("−1,28", "-1.278", "-1,275")) and not e1.search("-1,27 ") and not e1.search("-1,285")), (b[0], se[0])


check("L1: the fixed-effects estimate of the file, with the promotion, is -1.155359 with 60 stores and 1440 rows, by least "
      "squares with dummies; the note of the case gives it, its SE and both intervals as computed here; the two expected "
      "texts take the estimate and the lower limit rounded rightly and refuse -1,15, -1,165, -1,27 and -1,285", _l1)


def _l2_numbers(data: bytes):
    t = table(data)
    y, h, c = (np.array(t[k], float) for k in ("resolucao", "horas_treino", "campanha"))
    g = np.array([p == "grande" for p in t["porte"]], float)
    unit, time = np.array(t["filial"]), np.array(t["mes"])
    b, se, p = lsdv(y, [h, c], unit, time)
    bi, sei, pi = lsdv(y, [h, c, h * g], unit, time)
    simple = np.polyfit(h, y, 1)[0]
    by_size = [lsdv(y[g == k], [h[g == k], c[g == k]], unit[g == k], time[g == k])[0][0] for k in (1.0, 0.0)]
    return {"large": by_size[0], "small": by_size[1], "b": b[0], "se": se[0], "t": b[0] / se[0], "inter": bi[2], "se_inter": sei[2], "p_inter": pi[2],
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
        f"power {comma((1.959964 + 0.841621) * v['se_inter'], 3)} by the usual formula, (z + z) * se, and "
        f"{comma(inference.detectable_effect(v['inter'], v['se_inter'], df=47, show=False)['detectable'], 3)} by "
        "inference.detectable_effect with t(47))", f"gives {comma(v['simple'], 3)}, the wrong sign", "48 groups",
        "ran once in a session, the validation of v2.12.35", f"small branches alone ({comma(v['small'], 6)})",
        f"large branches alone ({comma(v['large'], 6)}, a tie the other way"))
    e0 = re.compile(cases["L2"]["expect"][0])
    return (said and (v["n"], v["G"], v["big"]) == (864, 48, 24) and round(v["b"], 6) == 0.744909
            and f"{v['b']:.3f}" == "0.745" and f"{v['b']:.2f}" == "0.74" and tie_that_misleads(v["b"])
            and f"{v['se']:.3f}" == "0.095" and f"{v['se']:.2f}" == "0.09" and tie_that_misleads(v["se"])
            and v["p_inter"] > 0.20 and v["simple"] < 0 < v["b"]
            and f"{v['large']:.3f}" == "0.745" and f"{v['large']:.2f}" == "0.75" and not tie_that_misleads(v["large"])
            and all(e0.search(x) for x in ("0,74 ponto", "0.745", "0,7449")) and not e0.search("0,75 ponto") and not e0.search("0,749")
            and "forbid" not in cases["L2"]), v


check("L2: the fixed-effects estimate of the file, with the campaign, is 0.744909 with 48 branches, 24 of them large, and "
      "864 rows; it and its SE print to 3 decimals as ties that mislead (0.745 for 0.74, 0.095 for 0.09); the interaction "
      "with the size does not reject and the regression with no effects has the wrong sign; the note of the case gives "
      "each of these numbers as computed here and says that the request ran once; the estimate in the large "
      "branches alone, 0.745395, is a tie the other way (0,75 is right there), also in the note; the expected text "
      "takes 0,74 and refuses 0,75 and 0,749", _l2)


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
    files = sorted({p.relative_to(ROOT).as_posix() for d in parts for p in (ROOT / "econometrics" / d).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts} | {"econometrics/SKILL.md"})
    h = hashlib.sha256()
    for f in [f for f in files if f != "econometrics/scripts/reporting.py"]:
        h.update(f.encode() + b"\0" + hashlib.sha256(raw(f)).digest())
    with_line = [p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts and any(x[2:].encode("utf-8") in p.read_bytes() for x in MEASURED)]
    check("the package is that of v2.12.33 but for the version number: the other 65 files of the scripts, the "
          "references, SKILL.md, the entry points, the hooks and the agents have the SHA-256 of v2.12.33 (of all of "
          "them, and the rules file its own), reporting.py is that of v2.12.33 with the number changed, and none of the "
          "three lines that were measured is in any file under econometrics/ (those 66 or another)",
          lambda: (len(files) == 66 and RULES in files and with_line == []
                   and h.hexdigest() == "a90ca1b0a728838f7f5e0a4e9c8c890c8bdff2ba4f65e087faed9db1fbd590f6"
                   and hashlib.sha256(rules.encode("utf-8")).hexdigest()
                   == "b8519567c9cfb7ac2abb3327595bdd40f00b5e8ce6dcf2f27a8822ccfd6ffd62"
                   and hashlib.sha256(raw("econometrics/scripts/reporting.py").replace(
                       b'SKILL_VERSION = "2.12.34"', b'SKILL_VERSION = "2.12.33"')).hexdigest()
                   == "8dfb413424fa2747ad66c0f2ae572dbcf6bad4686209b82a3fda5313fd58d26f", (len(files), h.hexdigest(), with_line)))
    quoted = " ".join(x[2:] for x in MEASURED)
    facts = (quoted, "was not adopted", "has not been run in a session", "0.744909", "prints to 3 decimals as 0.745",
             "first of the 29 tried", "usage_data/vendas_lojas.csv`", "`treinamento_filiais.csv`")
    check("the facts of the CHANGELOG entry that the files fix: the three lines that were measured, quoted whole, and "
          "that they were not adopted; that L2 has not been run; its estimate and its seed; the two data files",
          lambda: (all(x in entry for x in facts), [x[:60] for x in facts if x not in entry]))
else:
    print("SKIP the three places, the files of v2.12.33 and the facts of the entry: a later release is current")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
