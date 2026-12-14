"""
tools/answer_audit.py (v2.12.11): the checklist of a validation answer against what its scripts printed.

The transcripts here are written by the test, in the two shapes Claude Code keeps: the session file
(~/.claude/projects/<folder>/<id>.jsonl, one event per line with "type" user/assistant and "message") and the
stream-json of `claude -p` (the same events plus a final "result" event), in UTF-8 and UTF-16. The expected class of
each number is written by hand here, from the rules in the tool's docstring; no check computes it with the tool's own
helpers. Real transcripts are not in this repository (they carry the user's paths and requests); the measurement on
32 of them is in the development notes (claude/scripts/v21211/).

  1. reading numbers: decimal comma and point, thousands with a point or a space, exponents (e, × 10⁻⁶), percent and
     "pp", a trailing x, a minus sign; versions, dates, times, superscripts and subscripts are not numbers;
     significant digits;
  2. the classes, each with a case on each side of its boundary (3 digits for the same value, 4 for a rounding;
     input, read, constant, year, no source; percent as a share); whole numbers below 10 are not classed;
  3. which text is the final answer (after the last tool call; --all-text; the "result" event when there is no text
     after the last call); Bash and PowerShell outputs are printed, a Read result is not; a subagent's events are
     left out; code written with Write and Edit is input;
  4. signs of arithmetic: an operator before ≈ or =, "N vez(es)" and "N times" with a decimal N, on both sides
     (scientific notation, "p = 0,03", "29 vezes", a number printed or read as it is);
  5. warnings: WARNING, NOTICE, CAUTION and library warnings, with the action line, grouped by wording, with the
     numbers that reach the answer; a lowercase "warning" in a sentence is not one;
  6. the command line (text, --json, a file that cannot be read gives exit code 2) and the time on large inputs.

Run from the repository root:  python3 tests/test_answer_audit.py
Needs: the standard library only.
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("answer_audit", ROOT / "tools" / "answer_audit.py")
aa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aa)

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


TMP = Path(tempfile.mkdtemp(prefix="answer_audit_"))
_n = [0]


def transcript(steps, fmt="session", encoding="utf-8", result=None, sidechain=()):
    """Write a transcript. steps: ("user", text) | ("text", text) | ("tool", name, input, output). Returns its path."""
    ev, k = [], 0
    for s in steps:
        if s[0] == "user":
            ev.append({"type": "user", "message": {"role": "user", "content": s[1]}})
        elif s[0] == "text":
            ev.append({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": s[1]}]}})
        else:
            k += 1
            ev.append({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{k}", "name": s[1], "input": s[2]}]}})
            ev.append({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{k}", "content": s[3]}]}})
    for text in sidechain:
        ev.append({"type": "assistant", "isSidechain": True,
                   "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}})
    if fmt == "stream":
        ev.insert(0, {"type": "system", "subtype": "init", "tools": ["Bash"]})
        ev.append({"type": "result", "result": result if result is not None else "", "total_cost_usd": 0.1})
    _n[0] += 1
    path = TMP / f"t{_n[0]}.jsonl"
    path.write_bytes("\n".join(json.dumps(e, ensure_ascii=False) for e in ev).encode(encoding))
    return path


def classes(path, **kw):
    """number text -> class, for the numbers of the audited answer."""
    return {r["number"]: r["class"] for r in aa.audit(path, **kw)["numbers"]}


def one(answer, printed="", code="", read=None, request="Analyse the data."):
    steps = [("user", request), ("tool", "Write", {"file_path": "a.py", "content": code}, "File written"),
             ("tool", "Bash", {"command": "python a.py"}, printed)]
    if read is not None:
        steps.append(("tool", "Read", {"file_path": "out.json"}, read))
    steps.append(("text", answer))
    return transcript(steps)


# ------------------------------------------------------------------ 1. reading numbers
def read_(t):
    return [(n["text"], [float(f"{v:.12g}") for v, _ in n["readings"]], n["sig"], n["pct"]) for n in aa.numbers(t)]


check("decimal comma and point read alike, with the significant digits shown (0,285 and 0.285: 3; 1,00: 3; "
      "0,0025: 2)", read_("0,285 0.285 1,00 0,0025") == [("0,285", [0.285], 3, False), ("0.285", [0.285], 3, False),
                                                         ("1,00", [1.0], 3, False), ("0,0025", [0.0025], 2, False)],
      read_("0,285 0.285 1,00 0,0025"))
check("1.475 keeps both readings (decimal and thousands); 0.475 and 1.47 only the decimal one",
      read_("1.475 0.475 1.47") == [("1.475", [1.475, 1475.0], 4, False), ("0.475", [0.475], 3, False),
                                    ("1.47", [1.47], 3, False)], read_("1.475 0.475 1.47"))
check("thousands with a space, with both separators and with two points: 1 475, 759 242,5, 1.234,56, 1.234.567",
      [r[1] for r in read_("1 475 e 759 242,5 e 1.234,56 e 1.234.567")]
      == [[1475.0], [759242.5], [1234.56], [1234567.0]], read_("1 475 e 759 242,5 e 1.234,56 e 1.234.567"))
check("exponents: 3.16e-12, 1,317 × 10⁻⁶ (one reading, never thousands), 9×10⁻¹², 2,5 × 10^3",
      [r[1] for r in read_("3.16e-12 1,317 × 10⁻⁶ 9×10⁻¹² 2,5 × 10^3")]
      == [[3.16e-12], [1.317e-06], [9e-12], [2500.0]], read_("3.16e-12 1,317 × 10⁻⁶ 9×10⁻¹² 2,5 × 10^3"))
check("percent (4,0%, (0,75%)), pp and p.p. are percentages; 5,8x is 5.8; the minus sign − is read",
      read_("4,0% (0,75%) −18,2 pp +1,15 p.p. 5,8x −0,21")
      == [("4,0%", [4.0], 2, True), ("0,75%", [0.75], 2, True), ("−18,2", [-18.2], 3, True),
          ("+1,15", [1.15], 3, True), ("5,8x", [5.8], 2, False), ("−0,21", [-0.21], 2, False)],
      read_("4,0% (0,75%) −18,2 pp +1,15 p.p. 5,8x −0,21"))
check("not numbers: a version (2.12.10), a date (02/01/2018), a time (11:41:39), digits inside a word (x2, A3), "
      "superscripts and subscripts (0,99⁴⁰⁰ gives 0,99 only; λ₆₀ nothing)",
      read_("v 2.12.10, 02/01/2018 11:41:39 x2 A3 0,99⁴⁰⁰ λ₆₀") == [("0,99", [0.99], 2, False)],
      read_("v 2.12.10, 02/01/2018 11:41:39 x2 A3 0,99⁴⁰⁰ λ₆₀"))

# ------------------------------------------------------------------ 2. the classes
c = classes(one("Valores: 0,285; 0,28; −0,123; 12,34%; 12,34.",
                printed="theta 0.285\nrho 0.28\nb -0.123\nshare 0.1234"))
check("same value printed: 3 digits is 'printed' (0,285; −0,123 against -0.123), 2 digits is a 'weak match' (0,28)",
      c.get("0,285") == "printed" and c.get("−0,123") == "printed" and c.get("0,28") == "weak match", c)
check("a percent is compared with the printed share (12,34% and 12,34 pp against 0.1234: printed); without % it "
      "is not (12,34: no source)",
      c.get("12,34%") == "printed" and c.get("12,34") == "no source" and
      [r["class"] for r in aa.audit(one("Valores: 12,34 pp.", printed="share 0.1234"))["numbers"]] == ["printed"], c)
c = classes(one("A: 0,2853. B: 0,285. C: 0,2854. D: 2,854.", printed="x 0.28531\ny 2.85"))
check("a rounding of a printed value: 4 digits is 'rounded' (0,2853 from 0.28531), 3 is a 'weak match' (0,285); "
      "a 4-digit number that is not a rounding has no source (0,2854; 2,854 against 2.85)",
      c.get("0,2853") == "rounded" and c.get("0,285") == "weak match" and c.get("0,2854") == "no source"
      and c.get("2,854") == "no source", c)
c = classes(one("q = 0,05, n = 1500, alpha 0,10.", printed="nothing here", code="q = 0.05\nn = 1500",
                request="use alpha 0.10"))
check("numbers of the code and of the request are 'input' (0,05 and 1500 in the code, 0,10 in the request)",
      c == {"0,05": "input", "1500": "input", "0,10": "input"}, c)
c = classes(one("M = 1,463 e 2,718.", printed="ok", read='{"breakdown": 1.4631, "e": 2.7183}'))
check("a value only in a file read is 'read' (1,463 and 2,718 from 1.4631 and 2.7183)",
      c == {"1,463": "read", "2,718": "read"}, c)
c = classes(one("z de 1,96 e 1,97; em 2020 e 2101; 2020,5; cerca de 4.700 dólares.", printed="ok"))
check("1,96 is a 'constant' and 1,97 is not; 2020 is a 'year', 2101 and 2020,5 are not; 4.700 with no source",
      c == {"1,96": "constant", "1,97": "no source", "2020": "year", "2101": "no source", "2020,5": "no source",
            "4.700": "no source"}, c)
c = classes(one("Foram 7 lags, 3 grupos e 10 dias.", printed="ok"))
check("whole numbers below 10 are not classed; 10 is", c == {"10": "no source"}, c)
c = classes(one("Valor 0,285.", printed="0.285", code="x = 0.285"))
check("printed wins over input when both hold the value", c == {"0,285": "printed"}, c)

# ------------------------------------------------------------------ 3. which text is audited
p = transcript([("user", "go"), ("text", "Vou calcular 0,111."), ("tool", "Bash", {"command": "python a.py"}, "0.222"),
                ("text", "Primeiro 0,333."), ("text", "Depois 0,222.")])
a = aa.audit(p)
check("the final answer is the text after the last tool call, in order (0,333 and 0,222), not the text before it",
      [r["number"] for r in a["numbers"]] == ["0,333", "0,222"], a["numbers"])
check("--all-text audits every text of the assistant (0,111 too)",
      [r["number"] for r in aa.audit(p, all_text=True)["numbers"]] == ["0,111", "0,333", "0,222"])
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py"}, "0.444")], fmt="stream",
               result="Resultado 0,444 e 0,555.")
check("stream-json with no text after the last call: the 'result' event is the answer",
      classes(p) == {"0,444": "printed", "0,555": "no source"}, classes(p))
p = transcript([("user", "go"), ("tool", "PowerShell", {"command": "py a.py"}, "beta 0.777"),
                ("tool", "Read", {"file_path": "b.txt"}, "gamma 0.888"), ("text", "0,777 e 0,888.")],
               fmt="stream", encoding="utf-16", result="0,777 e 0,888.")
check("UTF-16 stream-json is read; a PowerShell output is printed, a Read result is not",
      classes(p) == {"0,777": "printed", "0,888": "read"}, classes(p))
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py"}, "0.444"), ("text", "Fim: 0,444.")],
               sidechain=["Subagente: 0,999."])
check("a subagent's events (isSidechain) are not the answer", classes(p) == {"0,444": "printed"}, classes(p))
p = transcript([("user", "go"), ("tool", "Write", {"file_path": "a.py", "content": "k = 3"}, "ok"),
                ("tool", "Edit", {"file_path": "a.py", "old_string": "k = 3", "new_string": "k = 0.613"}, "ok"),
                ("tool", "Bash", {"command": "python a.py"}, "done"), ("text", "Com k = 0,613.")])
check("a value written with Edit is input", classes(p) == {"0,613": "input"}, classes(p))
p = transcript([("user", "go"), ("tool", "Bash", {"command": "ls"}, "a.py")])
a = aa.audit(p)
check("a session that ends on a tool call has an empty answer, and the report says so",
      a["answer_chars"] == 0 and "no final answer found" in aa.report(a))


# ------------------------------------------------------------------ 4. signs of arithmetic
def signs(answer, printed="ok", read=None):
    return [(s["kind"], s["number"], s["rounds_a_printed_value"])
            for s in aa.audit(one(answer, printed=printed, read=read))["arithmetic"]]


check("an operator before ≈ is a sign (a power in superscript: 0,99⁴⁰⁰ ≈ 1,8%; a root: √1,59 ≈ 1,26)",
      signs("A chance é 0,99⁴⁰⁰ ≈ 1,8%. Em DP: √1,59 ≈ 1,26.")
      == [("operator before ≈", "1,8%", False), ("operator before ≈", "1,26", False)],
      signs("A chance é 0,99⁴⁰⁰ ≈ 1,8%. Em DP: √1,59 ≈ 1,26."))
check("an operator before = is a sign (1 − 3/12 = 75%); scientific notation and a plain p = 0,03 are not "
      "(p ≈ 9×10⁻¹², p = 0,03, R² = 0,41)",
      signs("Limite: 1 − 3/12 = 75%. E p ≈ 9×10⁻¹². E p = 0,03. R² = 0,41.") == [("operator before =", "75%", False)],
      signs("Limite: 1 − 3/12 = 75%. E p ≈ 9×10⁻¹². E p = 0,03. R² = 0,41."))
check("a number in scientific notation before ≈ is notation, not arithmetic (1,2×10⁻³ ≈ 0,0012)",
      signs("A taxa 1,2×10⁻³ ≈ 0,0012 por dia.") == [], signs("A taxa 1,2×10⁻³ ≈ 0,0012 por dia."))
check("the operator must be in the 30 characters before the sign (3/12 far before = 75% is not)",
      signs("Com 3/12 visitas convertidas no primeiro mês de teste da loja, o limite = 75%.") == [])
check("'N vez(es)' and 'N times' with a decimal N are signs (1,74 vez; 2,2 vezes; 1.5 times), a whole N is not "
      "(29 vezes, 1 vez em 20)",
      signs("Pesaria 1,74 vez. Cerca de 2,2 vezes. About 1.5 times. Reestimado 29 vezes, 1 vez em 20.")
      == [("times", "1,74", False), ("times", "2,2", False), ("times", "1.5", False)],
      signs("Pesaria 1,74 vez. Cerca de 2,2 vezes. About 1.5 times. Reestimado 29 vezes, 1 vez em 20."))
check("a sign whose number is printed as it is with 3 digits is dropped (1,74 against 1.74); with 2 digits it is kept "
      "and says a printed value rounds to it (2,2 against 2.16x)",
      signs("Pesaria 1,74 vez. Cerca de 2,2 vezes.", printed="ratio 1.74\nratio 2.16x") == [("times", "2,2", True)],
      signs("Pesaria 1,74 vez. Cerca de 2,2 vezes.", printed="ratio 1.74\nratio 2.16x"))
check("a sign whose number is in a file read, with 3 digits, is dropped (1,46 vez against a JSON read)",
      signs("Mais de 1,46 vez.", read='{"mbar": 1.46}') == [], signs("Mais de 1,46 vez.", read='{"mbar": 1.46}'))

# ------------------------------------------------------------------ 5. warnings
out = ("  WARNING: excess kurtosis 10.30 (normal = 0): heavy tails\n    action: use a t distribution\n"
       "  WARNING: excess kurtosis 5.00 (normal = 0): heavy tails\n    action: use a t distribution\n"
       "  NOTICE: 7 missing values: the filter skips them\n"
       "C:\\Users\\Some One\\x.py:12: UserWarning: the optimiser did not converge\n"
       "Warning: persistence 0.9956: shocks last for months\n"
       "a warning in lowercase inside a sentence\n"
       "CAUTION 2 rows dropped\n")
a = aa.audit(one("A curtose de 10,30 indica caudas pesadas; persistência 0,9956; 7 dias faltantes.", printed=out))
ws = {w["text"].split(":")[0].split(" ")[0]: w for w in a["warnings"]}
check("one entry per wording (the two kurtosis lines differ only in digits: printed 2 times), with its action line",
      len([w for w in a["warnings"] if "kurtosis" in w["text"]]) == 1
      and [w for w in a["warnings"] if "kurtosis" in w["text"]][0]["times"] == 2
      and "action: use a t distribution" in [w for w in a["warnings"] if "kurtosis" in w["text"]][0]["text"],
      a["warnings"])
check("WARNING, NOTICE, CAUTION, a library warning after a file:line with a space in the path, and 'Warning:' are "
      "found; a lowercase 'warning' in a sentence is not (5 entries)",
      len(a["warnings"]) == 5 and any(w["text"].startswith("UserWarning: the optimiser") for w in a["warnings"])
      and not any("lowercase" in w["text"] for w in a["warnings"]), [w["text"] for w in a["warnings"]])
k = [w for w in a["warnings"] if "kurtosis" in w["text"]][0]
pers = [w for w in a["warnings"] if w["text"].startswith("Warning: persistence")][0]
miss = [w for w in a["warnings"] if w["text"].startswith("NOTICE")][0]
check("the numbers of a warning that reach the answer are listed (10.30 as 10,30; 0.9956); a warning whose numbers "
      "do not reach the answer has none; numbers with fewer than 3 significant digits (7, 0) are not used as a hint",
      k["numbers_in_answer"] == ["10.30"] and pers["numbers_in_answer"] == ["0.9956"]
      and miss["numbers_in_answer"] == [], (k, pers, miss))
a2 = aa.audit(one("Em 60% das janelas; o erro foi 15,9.", printed="WARNING: the tolerance is 60% of the effect (SE 15.85)"))
check("a warning number with 2 significant digits that appears in the answer is not a hint (60%); one with 3 is "
      "(15.85 is not 15,9: none)", a2["warnings"][0]["numbers_in_answer"] == [], a2["warnings"])
a3 = aa.audit(one("O erro foi 15,85.", printed="WARNING: the tolerance is 60% of the effect (SE 15.85)"))
check("... and 15.85 written 15,85 in the answer is one", a3["warnings"][0]["numbers_in_answer"] == ["15.85"], a3["warnings"])
rep = aa.report(a)
check("the report says the warning list is a hint, not a finding, and that the tool does not judge the interpretation",
      "a number of the warning in the answer is a hint" in rep and "it does not judge the interpretation" in rep, rep[:400])

# ------------------------------------------------------------------ 6. command line and time
p = one("Valor 0,285 e 4.700.", printed="0.285")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    code = aa.main([str(p)])
txt = buf.getvalue()
check("text report: exit 0, the counts per class, the 'no source' list with 4.700",
      code == 0 and "numbers: no source 1, weak match 0, read 0, input 0, constant 0, year 0, rounded 0, printed 1" in txt
      and "-- numbers with no source (1)" in txt and "4.700" in txt, txt[:600])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    code = aa.main([str(p), "--json"])
js = json.loads(buf.getvalue())
check("--json: a list with one object per transcript, with counts, numbers, arithmetic and warnings",
      code == 0 and isinstance(js, list) and len(js) == 1
      and set(js[0]) >= {"counts", "numbers", "arithmetic", "warnings", "answer_chars"})
err = io.StringIO()
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
    code = aa.main([str(TMP / "missing.jsonl"), str(p)])
check("a file that cannot be read gives exit code 2 and a message; the other files are still audited",
      code == 2 and "cannot read" in err.getvalue())
big_out = "\n".join(f"row {i} value {i * 0.001234:.6f} se {i * 0.37:.3f}" for i in range(40000))
big_ans = " ".join(f"{(i * 7919) % 100000 / 1000:.3f}".replace(".", ",") for i in range(3000))
p = one(big_ans + ". Fim.", printed=big_out)
t0 = time.time()
a = aa.audit(p)
dt = time.time() - t0
check(f"a transcript of {p.stat().st_size // 1024} kB (40000 printed rows, 3000 numbers in the answer) is audited in "
      "under 20 s", dt < 20 and len(a["numbers"]) == 3000, round(dt, 2))
t0 = time.time()
aa.numbers("1 " * 200000)
aa.numbers("1," * 200000)
aa.arithmetic_signs(("≈ " + "1/2 " * 50) * 2000, aa.Pool([]))
check("number reading and the signs do not grow faster than the text (pathological inputs of ~400 kB in under 10 s)",
      time.time() - t0 < 10, round(time.time() - t0, 2))
check("the chance rates in the code are the ones the docstring states",
      aa.EXACT_CHANCE == {1: "59%", 2: "33%"} and aa.ROUND_CHANCE == {1: "88%", 2: "56%", 3: "15%"}
      and "59%, 33%, 10% and 1%" in aa.__doc__ and "88%, 56%, 15%" in aa.__doc__)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if sum(ok) == len(ok) else 1)
