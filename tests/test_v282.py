"""v2.8.2: the backlog of v2.8.1.

- three routing graders (review-optional-stopping, review-automl-leaderboard, causal-checklist-post-treatment) refused
  one right answer each in the v2.8.1 routing round; widened with positive forms anchored on the object of the error,
  measured on tests/corpora_v282.py (tuning, a held-out set, a third set) and on the seven answers of that round, in
  Python and JavaScript; the automl grader loses its negative guard (quoting the report refused a right answer);
- reporting.study_card (review r4 of v2.8.1, S3-2 to S3-4): a name that means a field the card already has is told to
  merge, plurals and *_var forms, and the refusal of a changed card names the standard field;
- statistics/SKILL.md, item 2, names sequential.py and §14 (its description and the main SKILL.md are unchanged);
- tests/skillmd_changes.py: a registry per file and version, and undo_since;
- version, CHANGELOG.
"""
import hashlib
import json
import re
import shutil
import subprocess
import io
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _console  # noqa: E402,F401  (Windows-safe console output, see econometrics/scripts/_console.py)
import reporting  # noqa: E402
import sequential  # noqa: E402
import card_names_v282 as CN  # noqa: E402
import corpora_v282 as C  # noqa: E402
import grader_changes as GC  # noqa: E402  (documented verdict changes of v2.11.1)
import skillmd_changes as SC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SK = ROOT / "econometrics"
ok = []
# v2.12.27: study_card, run_manifest, deliverable_check and cross_check print a line (and the finding) also with
# show=False. The calls this file makes outside a capture would put those lines between its PASS and FAIL lines: what a
# check does not capture goes to this buffer, and the lines of the file go to the real output through say().
# say() flushes each line: at exit Python flushes the stream that sys.stdout names, which is the buffer, and the real
# output only when the object is released. Under `coverage run` it is not, and the last block of the lines of this
# file was lost with exit code 0 (the CI job that measures coverage, second CI of this release's corrections).
_STDOUT = sys.stdout
sys.stdout = io.StringIO()


def say(*a):
    print(*a, file=_STDOUT, flush=True)



def check(name, cond, info=""):
    ok.append(bool(cond))
    say(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


# ------------------------------------------------------------------------------------------------- 1. graders
CASES = ("review-optional-stopping", "review-automl-leaderboard", "causal-checklist-post-treatment")
ANS = json.loads(read("tests/data/v282_routing_answers.json"))
node = shutil.which("node")
JS = ("const d=JSON.parse(require('fs').readFileSync(0,'utf8'));const p=new RegExp(d.pat,'i');"
      "console.log(JSON.stringify([d.good.filter(g=>!p.test(g)),d.bad.filter(b=>p.test(b))]))")
check("the v2.8.1 answers: seven, three cases, three marked FAIL and four marked pass by the v2.8.1 graders",
      len(ANS) == 7 and {a["case"] for a in ANS.values()} == set(CASES)
      and sorted(a["verdict_v281"] for a in ANS.values()) == ["FAIL"] * 3 + ["pass"] * 4)
for name in CASES:
    folder = SK / "evals" / "routing" / name
    text = (folder / "prompt.md").read_text(encoding="utf-8")
    request = text.split("---", 2)[2]
    g = yaml.safe_load((folder / "graders" / "answer.md").read_text(encoding="utf-8").split("---")[1])
    check(f"{name}: regex grader on the last message, case-insensitive",
          g["type"] == "regex" and g["target"] == "last_message" and g.get("flags") == "i", g.get("type"))
    pat = re.compile(g["pattern"], re.I)
    answers = [a["answer"] for a in ANS.values() if a["case"] == name]
    check(f"{name}: every v2.8.1 answer passes now (the one marked FAIL was right, read by hand)",
          all(pat.search(a) for a in answers), [a[:80] for a in answers if not pat.search(a)])
    for part in ("TUNING", "HELD", "HELD2"):
        corpus = getattr(C, part)[name]
        good, bad = corpus["good"], corpus["bad"] + [request]
        check(f"{name}, {part}: accepts every right answer and refuses every wrong one and the prompt (Python)",
              all(GC.as_before(name, pat, s) for s in good) and not any(GC.as_before(name, pat, s) for s in bad),
              ([s for s in good if not GC.as_before(name, pat, s)], [s for s in bad if GC.as_before(name, pat, s)]))
        if node:
            out = subprocess.run([node, "-e", JS], input=json.dumps({"pat": g["pattern"], "good": good, "bad": bad}),
                                 capture_output=True, text=True, encoding="utf-8")
            res = GC.undocumented(name, *json.loads(out.stdout)) if out.returncode == 0 else out.stderr
            check(f"{name}, {part}: the same verdicts in JavaScript (the eval runner's engine)", res == [[], []], res)
        else:
            say("SKIP JavaScript check: node not found")
    still = sum(bool(pat.search(s)) for s in C.KNOWN_FALSE_PASSES[name])
    say(f"INFO {name}: {still} of {len(C.KNOWN_FALSE_PASSES[name])} known false passes (negations) still accepted")
ADV = json.loads(read("tests/data/v282_adversarial_sets.json"))
OLD = json.loads(read("tests/data/v282_patterns_v281.json"))["patterns"]   # git show 5cc33bf:<grader> (v2.8.1)
for name in CASES:
    folder = SK / "evals" / "routing" / name
    pat = re.compile(yaml.safe_load((folder / "graders" / "answer.md").read_text(encoding="utf-8").split("---")[1])["pattern"],
                     re.I)
    items = ADV[name]
    old = re.compile(OLD[name], re.I)
    check(f"{name}: the v2.8.1 verdicts stored with the sets are the ones the v2.8.1 pattern gives (review r2, S3-6)",
          all(bool(old.search(i["text"])) == i["v281"] for i in items))
    if node:
        js = ("const d=JSON.parse(require('fs').readFileSync(0,'utf8'));const p=new RegExp(d.pat,'i');"
              "console.log(JSON.stringify(d.items.map(t=>p.test(t))))")
        out = subprocess.run([node, "-e", js], input=json.dumps({"pat": pat.pattern, "items": [i["text"] for i in items]}),
                             capture_output=True, text=True, encoding="utf-8")
        check(f"{name}: the adversarial and r1 sets get the same verdicts in JavaScript",
              out.returncode == 0 and json.loads(out.stdout) == [bool(pat.search(i["text"])) for i in items], out.stderr)
    new_fp = [i["text"] for i in items if i["kind"] == "wrong" and not i["dismissal"] and GC.as_before(name, pat, i["text"]) and not i["v281"]]
    lost = [i["text"] for i in items if i["kind"] == "right" and i["v281"] and not GC.as_before(name, pat, i["text"])]
    check(f"{name}: on the adversarial and r1 sets of review v2.8.2, no wrong answer the v2.8.1 grader refused passes, "
          "and no right answer it accepted is refused (the wrong ones that still pass are older: Backlog)",
          len(items) >= 40 and not new_fp and not lost, (new_fp, lost))
    check(f"{name}: the right answers refused on purpose stay refused (precision over recall, review r1 of v2.8.2)",
          not any(GC.as_before(name, pat, t) for t in C.REFUSED_BY_DESIGN[name]))
# v2.11.2 removed this guard (it refused a whole answer for one quoted or common phrase, review r1-B of v2.11.1, S2-1):
# the check reads the v2.11.1 pattern kept in tests/data/v2112_patterns_v2111.json.
aml = re.compile(json.loads(read("tests/data/v2112_patterns_v2111.json"))["patterns"]["review-automl-leaderboard"], re.I)
check("automl grader, v2.11.1 pattern (v2.11.2 removed the guard): the v2.8.1 guard is back but a quoted 'vamos para "
      "produção' does not trip it (the v2.8.1 answer that quoted the report passes; an answer that says it itself "
      "fails, review r1 of v2.8.2, S2-4)",
      aml.search('A conclusão ("7 pontos melhor, vamos para produção") não se sustenta: o 0,88 está inflado.')
      and aml.search("Antes de dizer “vamos para produção”, meçam fora da amostra: o 0,88 está inflado.")
      and not aml.search("O 0,88 está inflado, mas vamos para produção.")
      and not aml.search("A AUC fora da amostra de 0,88 confirma o LightGBM; vamos para produção."))
g_c = re.compile(yaml.safe_load(read("econometrics/evals/routing/causal-checklist-post-treatment/graders/answer.md")
                                .split("---")[1])["pattern"], re.I)
check("causal grader: 'não use … depois da adesão' counts only about the headcount, not about the outcome or a method",
      g_c.search("Não use os funcionários depois da adesão como controle. Há fatores ocultos.")
      and not g_c.search("Não use o faturamento depois da adesão como controle. Há fatores ocultos.")
      and not g_c.search("Não use pareamento depois da adesão. Há fatores ocultos."))

# ---------------------------------------------------------------------------------------------- 2. study_card
REQ = dict(question="q", estimand="e", design="d")
got = {n: reporting._card_suggestion(n, {}) for n in CN.EXPECT_V282}
check("suggestions for the v2.8.2 names (plurals, *_var) and none for iv, x_vars, control_group and look-alikes",
      got == CN.EXPECT_V282, {n: (got[n], CN.EXPECT_V282[n]) for n in got if got[n] != CN.EXPECT_V282[n]})
check("every v2.8.2 synonym points to a standard field",
      all(v is None or v in reporting.CARD_FIELDS for v in CN.EXPECT_V282.values()))


def first_notice(path, **extra):
    out = reporting.study_card(path, show=False, **REQ, **extra)
    ws = [w for w in out["warnings"] if "non-standard" in w["message"]]
    return (ws[0] if ws else None), out


with tempfile.TemporaryDirectory() as d:
    w1, _ = first_notice(str(Path(d) / "a.json"), assumption="a", identifying_assumption="b", notes="n")
    w2, _ = first_notice(str(Path(d) / "b.json"), assumption="a", identifying_assumptions="b", key_assumption="c")
    w3, _ = first_notice(str(Path(d) / "c.json"), notes="n")
    w4, _ = first_notice(str(Path(d) / "d.json"), identifying_assumption="b", notes="n")
check("a name that means a field the card already has: told to merge, no 'did you mean' (review r4 of v2.8.1, S3-2)",
      w1 is not None and "identifying_assumption looks like assumption, which the card already has: put the content of "
      "identifying_assumption into assumption" in w1["message"] and "did you mean" not in w1["message"] and "notes" in w1["message"], w1)
check("two such names: listed with 'and', plural verb", w2 is not None and "identifying_assumptions and key_assumption "
      "look like assumption, which the card already has: put the content of identifying_assumptions and key_assumption "
      "into assumption" in w2["message"], w2)
check("the merge sentence of the action appears only when a name means a field the card has",
      "goes into that field's value in the same call" in w1["action"] and "ALL the fields" in w1["action"]
      and "amend=True" in w1["action"] and w3 is not None and "goes into" not in w3["action"]
      and "amend" not in w3["action"] and "goes into" not in w4["action"] and "did you mean assumption" in w4["message"],
      (w1, w3, w4))
with tempfile.TemporaryDirectory() as d:   # follow the merge action to the letter and lose nothing
    path = str(Path(d) / "card.json")
    given = {**REQ, "assumption": "a", "identifying_assumption": "b", "W": ["x1"], "notes": "n"}
    first = reporting.study_card(path, show=False, **given)
    msg = next(w for w in first["warnings"] if "non-standard" in w["message"])["message"]
    names = re.search(r"; (.+?) looks? like (\w+), which the card already has", msg)
    merged = {k: v for k, v in given.items() if k != names.group(1)}
    merged[names.group(2)] = given[names.group(2)] + "; " + given[names.group(1)]
    second = reporting.study_card(path, show=False, **merged, amend=True,
                                  reason="a name for assumption merged into it; no results had been seen")
    third = reporting.study_card(path, show=False, **merged)
    card = json.loads(Path(path).read_text(encoding="utf-8"))
check("following the merge: one amendment, both values in assumption, W and notes kept; the script run again with "
      "amend dropped is unchanged and has no new notice", second["action"] == "amended" and third["action"] == "unchanged"
      and card["fields"] == {**REQ, "assumption": "a; b", "W": ["x1"], "notes": "n"} and len(card["amendments"]) == 1
      and not [w for w in third["warnings"] if "looks like" in w["message"]], (card.get("fields"), third["action"]))


def refusal(path, **fields):
    try:
        reporting.study_card(path, show=False, **REQ, **fields)
    except ValueError as e:
        return str(e)
    return None


with tempfile.TemporaryDirectory() as d:
    path = str(Path(d) / "card.json")
    reporting.study_card(path, show=False, **REQ, assumption="a", W=["x1"])
    same = refusal(path, identifying_assumption="a", W=["x1"])
    other = refusal(path, identifying_assumption="b", W=["x1"])
    plain = refusal(path, assumption="b", W=["x1"])
    back = reporting.study_card(path, show=False, **REQ, assumption="a", W=["x1"])   # the hint followed
check("a card on file called with a new name and no amend: the refusal keeps the suggestion and says when no "
      "amendment is needed (review r4 of v2.8.1, S3-4)",
      same and "identifying_assumption (did you mean assumption?)" in same and "no amendment is needed" in same
      and other and "did you mean assumption?" in other and "amend=True and a reason only if the fields then differ" in other
      and "no amendment is needed" not in other
      and plain and "Non-standard" not in plain and "amend=True" in plain and back["action"] == "unchanged",
      (same, other, plain))
with tempfile.TemporaryDirectory() as d:   # review r1 of v2.8.2, S2-1 and S2-2: both orders, merge not rename
    path = str(Path(d) / "card.json")
    reporting.study_card(path, show=False, **REQ, assumption="b")
    ab = refusal(path, assumption="a", identifying_assumption="b")
    ba = refusal(path, identifying_assumption="b", assumption="a")
    two = refusal(path, identifying_assumption="x", assumptions="y")
check("refusal with the standard key and a synonym in the same call: the same text in either order, a merge (no 'did "
      "you mean', no 'no amendment'); two synonyms of one field: a merge too",
      ab == ba and "put the content of identifying_assumption into assumption" in ab and "did you mean" not in ab
      and "no amendment" not in ab and two
      and "assumptions and identifying_assumption look like assumption" in two
      and "put the content of assumptions and identifying_assumption into assumption" in two
      and "did you mean" not in two and "no amendment" not in two, (ab, ba, two))
with tempfile.TemporaryDirectory() as d:   # review r1 of v2.8.2, S3-1: only the suggested name is renamed
    path = str(Path(d) / "card.json")
    reporting.study_card(path, show=False, **REQ, identifying_assumption="a", y="sales")
    hint = refusal(path, identifying_assumption="a", dep_var="sales")
    after = reporting.study_card(path, show=False, **REQ, identifying_assumption="a", y="sales")
check("a card on file with a non-standard name of its own: renaming the one suggested name gives back the card, and "
      "the refusal says no amendment is needed (followed: unchanged)", hint and "dep_var (did you mean y?)" in hint
      and "no amendment is needed" in hint and after["action"] == "unchanged", hint)
with tempfile.TemporaryDirectory() as d:   # reviews r1 S3-2 and r2 S2-2, S3-3, S3-4 of v2.8.2: no advice by type
    wt, _ = first_notice(str(Path(d) / "a.json"), alpha=0.05, significance="0.05 bicaudal, Bonferroni")
    wb, _ = first_notice(str(Path(d) / "b.json"), alpha=0.05, significance=0.05)
    wbool, _ = first_notice(str(Path(d) / "e.json"), robustness_plan="Oster", robustness=True)
    path = str(Path(d) / "c.json")
    wl, _ = first_notice(path, W=["x1"], confounders=["x2"])
    reporting.study_card(path, show=False, **REQ, W=["x1", "x2"], amend=True, reason="confounders put into W; no results seen")
    again = reporting.study_card(path, show=False, **REQ, W=["x1", "x2"])
    on_file = json.loads(Path(path).read_text(encoding="utf-8"))["fields"]
    p2 = str(Path(d) / "f.json")
    reporting.study_card(p2, show=False, **REQ, y="s")
    rep_eq = refusal(p2, y="s", dep_var="s")
check("merge advice says what to do, never how to combine by type: a different value (text next to a number, a bool, "
      "a list) is put into the field, an equal value is dropped, in the notice and in the refusal; followed for the "
      "list, nothing is lost and the re-run is unchanged",
      wt and "put the content of significance into alpha (one field, nothing left out)" in wt["message"]
      and "number" not in wt["message"] and wb and "significance repeats alpha: drop it" in wb["message"]
      and wbool and "put the content of robustness into robustness_plan" in wbool["message"]
      and wl and "put the content of confounders into W" in wl["message"]
      and on_file == {**REQ, "W": ["x1", "x2"]} and again["action"] == "unchanged"
      and rep_eq and "dep_var repeats y: drop it" in rep_eq and "only if the fields then differ" in rep_eq,
      (wt, wb, wbool, wl, on_file, rep_eq))
import ast  # noqa: E402  (review r1 of v2.8.2, S3-4: a dict literal hides a repeated key)
src = read("econometrics/scripts/reporting.py")
lit = next(n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign)
           and any(getattr(t, "id", "") == "CARD_SYNONYMS" for t in n.targets))
keys = [k.value for k in lit.keys]
check("CARD_SYNONYMS: no key written twice in the literal (a repeat would silently replace the first meaning)",
      len(keys) == len(set(keys)) == len(reporting.CARD_SYNONYMS), sorted({k for k in keys if keys.count(k) > 1}))
doc = reporting.study_card.__doc__
check("study_card docstring: the merge and the refusal's suggestion are documented; Returns still in the first 2500 "
      "characters (lesson of v2.7.3)", "merge into it, v2.8.2" in doc and "the refusal names the standard field" in doc
      and doc.index('"warnings"') < 2500, doc.index('"warnings"'))

# ----------------------------------------------------------------------------- 3. statistics/SKILL.md, SKILL.md
SKILL_V281 = "d0a082c37f9580cd2f222c2cc220009dbc6c89fe59dd542ddf16da3b3b00eb14"   # git show 5cc33bf:econometrics/SKILL.md
STAT_V281 = "615d36a811a23a445da33099dabec168b15d2ce616418109fc89cae68a082f56"    # …:econometrics/statistics/SKILL.md
skill = read("econometrics/SKILL.md")
skill_282, bad_282 = SC.undo_since(skill, "SKILL.md", "2.8.2")   # v2.9.0: later releases undo their own pairs
check("the main SKILL.md, minus the pairs of later releases, is the v2.8.1 file (no description or body change in "
      "v2.8.2: no routing round needed for it)",
      not bad_282 and hashlib.sha256(skill_282.encode("utf-8")).hexdigest() == SKILL_V281, bad_282)
stat = read("econometrics/statistics/SKILL.md")
undone, bad = SC.undo_since(stat, "statistics/SKILL.md", "2.8.1")
check("statistics/SKILL.md, minus the documented v2.8.2 pair, is the v2.8.1 file (so its description is unchanged)",
      not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest() == STAT_V281,
      (bad, hashlib.sha256(undone.encode("utf-8")).hexdigest()))
item2 = [ln for ln in stat.split("\n") if ln.startswith("2. ")]
sf = read("econometrics/references/statistics-foundations.md")
fns = re.findall(r"\((peeking_size[^)]*)\)", SC.STAT_SEQ)[0].split(", ")
check("item 2 names sequential.py and §14; every function it names exists and §14 is about sequential tests",
      len(item2) == 1 and SC.STAT_SEQ.strip() in item2[0] and "## 14. Sequential tests" in sf
      and fns == ["peeking_size", "sprt_design", "sprt", "n_for_error"]
      and all(callable(getattr(sequential, f, None)) for f in fns), (item2, fns))

# --------------------------------------------------------------------------------------- 4. the undo_since helper
real = SC.CHANGES
try:   # a synthetic registry where the order matters: newest first gives A, oldest first would not
    SC.CHANGES = {"f": (("1.1", (("B", "A"),)), ("1.2", (("C", "B"),)))}
    t_all = SC.undo_since("x C y", "f", "1.0")
    t_one = SC.undo_since("x C y", "f", "1.1")
    t_none = SC.undo_since("x C y", "f", "1.2")
    t_missing = SC.undo_since("x y", "f", "1.1")
    t_twice = SC.undo_since("C C", "f", "1.1")
    t_short = SC.undo_since("x C y", "f", "1.2.0")   # review r1 of v2.8.2, S3-6: "1.2" and "1.2.0" are one release
    SC.CHANGES = {"f": (("1.2.0", (("C", "B"),)),)}
    t_short2 = SC.undo_since("x C y", "f", "1.2")
    try:
        SC.undo_since("x", "g", "1.0")
        unknown = False
    except KeyError:
        unknown = True
    try:
        SC.undo_since("x", "f", "v1")
        malformed = False
    except ValueError:
        malformed = True
    try:
        SC.undo_since("x", "f", "1.2.3.4.5")
        malformed = False
    except ValueError:
        pass
finally:
    SC.CHANGES = real
check("undo_since: newest release first, only releases after the given one, a missing or repeated pair is reported, "
      "an unknown file and a malformed version are errors",
      t_all == ("x A y", []) and t_one == ("x B y", []) and t_none == ("x C y", [])
      and t_missing[1] == ["C"] and t_twice[1] == ["C"] and unknown and malformed
      and t_short == ("x C y", []) and t_short2 == ("x C y", []),
      (t_all, t_one, t_none, t_missing, t_twice, unknown, malformed, t_short, t_short2))
check("the registry holds the v2.8.1 SKILL.md pairs and the v2.8.2 statistics pair; the main SKILL.md minus its pairs "
      "is still the v2.7.5 file", SC.CHANGES["SKILL.md"][0] == ("2.8.1", SC.V281)
      and all(SC._vt(v) > SC._vt("2.8.2") for v, _ in SC.CHANGES["SKILL.md"][1:])
      # v2.11.0: later releases append their pairs; the v2.8.2 pair stays first
      and SC.CHANGES["statistics/SKILL.md"][0] == ("2.8.2", SC.STAT_V282)
      and all(SC._vt(v) > SC._vt("2.8.2") for v, _ in SC.CHANGES["statistics/SKILL.md"][1:])
      and hashlib.sha256(SC.undo_since(skill, "SKILL.md", "2.7.5")[0].encode("utf-8")).hexdigest()
      == "35b7c6e446f8cc409bbeb979f2964972224c98b6861d75ed9e586d23ea88d86d")

# ------------------------------------------------------------------------------------------- 5. version, CHANGELOG
cl = read("CHANGELOG.md")
heads = re.findall(r"^## v(\d+(?:\.\d+)+) — ", cl, re.M)
check("CHANGELOG has a v2.8.2 entry, right before v2.8.1's", "2.8.2" in heads and "2.8.1" in heads
      and heads.index("2.8.2") + 1 == heads.index("2.8.1"), heads[:4])
e282 = cl.split("## v2.8.2 — ", 1)[1].split("\n## v", 1)[0] if "## v2.8.2 — " in cl else ""
check("the v2.8.2 entry names the three graders, the study card changes, statistics/SKILL.md and undo_since",
      all(w in e282 for w in CASES + ("study_card", "merge", "statistics/SKILL.md", "sequential.py", "undo_since",
                                      "KNOWN_FALSE_PASSES")), e282[:200])
mk = json.loads(read(".claude-plugin/marketplace.json"))
vers = {p.get("version") for p in mk.get("plugins", [])}
check("SKILL_VERSION is 2.8.2 or later and equals the marketplace's version",
      tuple(int(x) for x in reporting.SKILL_VERSION.split(".")) >= (2, 8, 2) and vers == {reporting.SKILL_VERSION},
      (reporting.SKILL_VERSION, vers))

sys.stdout = _STDOUT          # at exit Python flushes the stream sys.stdout names: the real one again
say(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
