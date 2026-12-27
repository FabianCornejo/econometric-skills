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
  6. the command line (text, --json, a file that cannot be read gives exit code 2) and the time on large inputs;
  7. v2.12.25, each with a case on each side: two printed numbers a space apart, a currency sign or bold marks
     between an operator and its number, whole numbers that end in zeros, "mil" and "milhão" after a number, a
     conventional level after a comparison sign, a count of repetitions ("2.000 vezes"), a unit after a slash.
  8. v2.12.33: the numbers of the answer rounded again from a printed number that ends in a 5, with the seven answers
     of the validation sessions that had the last digit wrong, and a case on each side of each rule.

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
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401  (strings with non-ASCII characters; test_windows_console)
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
        elif s[0] == "user_block":
            ev.append({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": s[1]}]}})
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
    """number text -> class, for the numbers of the audited answer (each text once: see pairs())."""
    ps = pairs(path, **kw)
    assert len({n for n, _ in ps}) == len(ps), ps
    return dict(ps)


def pairs(path, **kw):
    """(number text, class) for each number of the audited answer, in order."""
    return [(r["number"], r["class"]) for r in aa.audit(path, **kw)["numbers"]]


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


check("decimal comma and point read alike; significant digits without leading or trailing zeros (0,285 and 0.285: "
      "3; 1,00: 1; 0,0025: 2; 2.400: 2 in both readings; 100: 1)",
      read_("0,285 0.285 1,00 0,0025 2.400 100") == [("0,285", [0.285], 3, False), ("0.285", [0.285], 3, False),
                                                     ("1,00", [1.0], 1, False), ("0,0025", [0.0025], 2, False),
                                                     ("2.400", [2.4, 2400.0], 2, False), ("100", [100.0], 1, False)],
      read_("0,285 0.285 1,00 0,0025 2.400 100"))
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
      == [("4,0%", [4.0], 1, True), ("0,75%", [0.75], 2, True), ("−18,2 pp", [-18.2], 3, True),
          ("+1,15 p.p.", [1.15], 3, True), ("5,8x", [5.8], 2, False), ("−0,21", [-0.21], 2, False)],
      read_("4,0% (0,75%) −18,2 pp +1,15 p.p. 5,8x −0,21"))
check("pp written without a space (12,3pp), 'pontos percentuais' after a space, and a thin space as thousands "
      "separator (1\u2009475)",
      read_("12,3pp; 4,5 pontos percentuais; 1\u2009475") == [("12,3pp", [12.3], 3, True),
                                                             ("4,5", [4.5], 2, True), ("1\u2009475", [1475.0], 4, False)],
      read_("12,3pp; 4,5 pontos percentuais; 1\u2009475"))
check("model orders and ISO dates are not numbers (GARCH(1,1), ARMA(2, 2), 2026-12-14); a number in parentheses is "
      "((1,25))", read_("GARCH(1,1) e ARMA(2, 2) em 2026-12-14; efeito (1,25)") == [("1,25", [1.25], 3, False)],
      read_("GARCH(1,1) e ARMA(2, 2) em 2026-12-14; efeito (1,25)"))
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
      pairs(one("Valores: 12,34 pp.", printed="share 0.1234")) == [("12,34 pp", "printed")], c)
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
c = classes(one("Foram 7 lags, 3 grupos e 10 dias; 5% de nível.", printed="ok"))
check("whole numbers below 10 are not classed; 10 is, and so is 5% (a percent sign)",
      c == {"10": "no source", "5%": "no source"}, c)
c = classes(one("Valor 0,285.", printed="0.285", code="x = 0.285"))
check("printed wins over input when both hold the value", c == {"0,285": "printed"}, c)
c = classes(one("Cerca de 1.400 clientes; 100% deles; 2,00 vezes; 0,123.", printed="a 1.4\nb 1\nc 2\nd 0.12300000000000001"))
check("review r1 S2-1: round numbers are weak (1.400 against 1.4, 100% against 1, 2,00 against 2: weak match); "
      "a value equal up to float noise is printed (0,123 against 0.12300000000000001)",
      c == {"1.400": "weak match", "100%": "weak match", "2,00": "weak match", "0,123": "printed"}, c)
a = aa.audit(one("Valores 0,28 e 0,29.", printed="rho 0.28\nsigma 0.2914"))
wk = {r["number"]: (r["how"], r["chance"]) for r in a["numbers"]}
check("a weak match says how it matched and the chance for its digits (0,28: same value, 28%; 0,29: rounding, 49%)",
      wk == {"0,28": ("same value", "28%"), "0,29": ("rounding", "49%")}, wk)
c = classes(one("Primeiro 0,2853; depois 0,2854.", printed="x 0.28525"))
check("the rounding boundary is inclusive (0,2853 from 0.28525 is rounded; 0,2854 is not)",
      c == {"0,2853": "rounded", "0,2854": "no source"}, c)
c = classes(one("A taxa é 0,0425 e 4,25%.", printed="share 4,25%\nother 0.0429"))
check("a printed percent is also a share (0,0425 against 4,25% printed: printed); an answer percent is compared at "
      "its own scale (4,25% against 0.0429: not the rounding)", c == {"0,0425": "printed", "4,25%": "printed"}, c)
c = classes(one("A taxa é 4,25%.", printed="other 0.0429"))
check("... 4,25% against 0.0429 alone has no source (half a unit of 4,25% is 0.00005 as a share)",
      c == {"4,25%": "no source"}, c)
c = classes(one("Valor 0,29.", printed="sigma 0.2914", read='{"x": 0.2911}'))
check("a weak match of the printed outputs wins over a file read (0,29)", c == {"0,29": "weak match"}, c)
c = classes(one("Taxa 0,05 e corte 0,137.", printed="alpha 0.05", code="alpha = 0.05\ncut = 0.137"))
check("review r1 S2-4: an input with 3 digits is input (0,137); with 1 or 2 digits a printed match comes first "
      "(0,05: weak match)", c == {"0,05": "weak match", "0,137": "input"}, c)
p = transcript([("user", "go"), ("tool", "Write", {"file_path": "C:/a/resumo.md", "content": "Taxa 75,0% e 0,137."}, "ok"),
                ("tool", "Bash", {"command": "cat > nota.txt <<'E'\n0,137\nE"}, ""),
                ("tool", "Bash", {"command": "python a.py"}, "ok"), ("text", "A taxa é 75,0% e o corte 0,137.")])
check("review r1 S2-4: a document the session wrote (.md by Write, .txt by a redirect) is not a source "
      "(75,0% and 0,137 have no source)", classes(p) == {"75,0%": "no source", "0,137": "no source"}, classes(p))
p = transcript([("user", "go"), ("tool", "Write", {"file_path": "a.py", "content": "x = 0.137"}, "ok"),
                ("tool", "Bash", {"command": "python a.py > saida.md"}, "ok"), ("text", "O corte 0,137.")])
check("... but a script that writes its output to a .md is still code: its numbers are input (0,137)",
      classes(p) == {"0,137": "input"}, classes(p))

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
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py --q 0.125"}, "done"), ("text", "Com q = 0,125.")])
check("a value only in a command is input", classes(p) == {"0,125": "input"}, classes(p))
p = transcript([("user_block", "Base directory for this skill: /x\nUse 0.137 as the cut."),
                ("tool", "Bash", {"command": "python a.py"}, "ok"), ("text", "O corte é 0,137.")])
check("a text block in a user message (how the skill's text arrives) is input, not the answer",
      pairs(p) == [("0,137", "input")], pairs(p))
p = transcript([("user", "go"), ("tool", "Bash", {"command": "ls"}, "a.py")])
a = aa.audit(p)
check("a session that ends on a tool call has an empty answer, and the report says so",
      a["answer_chars"] == 0 and "no final answer found" in aa.report(a))
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py"}, "0.512"),
                ("text", "O efeito é 0,512, e o IC vai de 0,137 a 0,9 com o teste de permutação."),
                ("tool", "Bash", {"command": "rm -f tmp.csv"}, ""), ("text", "Pronto, limpei.")])
a = aa.audit(p)
check("review r1 S3-1: an answer before a last cleanup command gives two notes (a longer text before the last call; "
      "no number in the final answer)", any("longer than the final answer" in x for x in a["notes"])
      and any("no number to audit" in x for x in a["notes"]), a["notes"])
p = transcript([("user", "first question"), ("tool", "Bash", {"command": "python a.py"}, "1"), ("text", "Um."),
                ("user", "<task-notification>done</task-notification>"), ("user", "second question"),
                ("tool", "Bash", {"command": "python b.py"}, "0.5"), ("text", "Dois: 0,5.")])
a = aa.audit(p)
check("review r1 S3-1: two typed requests give a note (a task notification is not a request)",
      any(x.startswith("2 requests typed") for x in a["notes"]), a["notes"])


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
check("review r1 S3-3: 'N,Nx maior' is a sign; a number that rounds a printed one with 3 digits drops the sign "
      "(4,21 from 4.213, with 1/3 in the window)",
      signs("O erro é 1,8x maior. Em 1/3 da amostra, média ≈ 4,21.", printed="m 4.213")
      == [("times", "1,8", False)], signs("O erro é 1,8x maior. Em 1/3 da amostra, média ≈ 4,21.", printed="m 4.213"))
check("a sign whose number is printed or read with 1 or 2 digits stays (0,8¹² ≈ 7% with 7 printed and 7% read)",
      signs("Seria 0,8¹² ≈ 7%.", printed="n 7", read='{"p": "7%"}') == [("operator before ≈", "7%", True)],
      signs("Seria 0,8¹² ≈ 7%.", printed="n 7", read='{"p": "7%"}'))
check("a round number printed in its short form does not drop a sign (√4 ≈ 2,00 with 2 printed)",
      signs("Raiz: √4 ≈ 2,00.", printed="r 2") == [("operator before ≈", "2,00", True)],
      signs("Raiz: √4 ≈ 2,00.", printed="r 2"))
check("a sign whose number is in a file read, with 3 digits, is dropped (1,46 vez against a JSON read)",
      signs("Mais de 1,46 vez.", read='{"mbar": 1.46}') == [], signs("Mais de 1,46 vez.", read='{"mbar": 1.46}'))

# ------------------------------------------------------------------ 5. warnings
out = ("  WARNING: excess kurtosis 10.30 (normal = 0): heavy tails\n    action: use a t distribution\n"
       "  WARNING: excess kurtosis 5.00 (normal = 0): heavy tails\n    action: use a t distribution\n"
       "  NOTICE: 7 missing values: the filter skips them\n"
       "C:\\Users\\Some One\\x.py:12: UserWarning: the optimiser did not converge\n"
       "Warning: persistence 0.9956: shocks last for months\n"
       "a warning in lowercase inside a sentence\n"
       "CAUTION: 2 rows dropped\n")
a = aa.audit(one("A curtose de 10,30 indica caudas pesadas; persistência 0,9956; 7 dias faltantes.", printed=out))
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
a2 = aa.audit(one("Em 57% das janelas; o erro foi 15,9.", printed="WARNING: the tolerance is 57% of the effect (SE 15.85)"))
check("a warning number with 2 significant digits that appears in the answer is not a hint (57%); one with 3 is "
      "(15.85 is not 15,9: none)", a2["warnings"][0]["numbers_in_answer"] == [], a2["warnings"])
a3 = aa.audit(one("O erro foi 15,85.", printed="WARNING: the tolerance is 57% of the effect (SE 15.85)"))
check("... and 15.85 written 15,85 in the answer is one", a3["warnings"][0]["numbers_in_answer"] == ["15.85"], a3["warnings"])
forms = ("[WARNING] the scores are serially correlated\n"
         "125:  WARNING: Independent routes disagree on the b\n"
         "<stdin>:3: Pandas4Warning: copy keyword\n"
         "sys:1: DtypeWarning: mixed types\n"
         "['WARNING: first finding', 'NOTICE: second finding']\n"
         "Conclusion: reject (WARNING: V_FE - V_RE is not positive definite)\n"
         "WARNING (quantile_regression): few observations\n"
         "    print(f\"WARNING: {msg}\")\n"
         "    warnings.warn(\"NOTICE: slow\")\n"
         "    msg = \"CAUTION: x\"\n"
         "a WARNING now says so in the docs\n")
got = [w["text"] for w in aa.audit(one("Nada.", printed=forms))["warnings"]]
check("review r1 S2-2: a label anywhere on a line after a non-word character and before ':' or ']' is a warning "
      "(bracketed, after grep -n, <stdin>:3:, sys:1:, two in a printed list, inside parentheses, with a (name))",
      got == ["WARNING] the scores are serially correlated", "WARNING: Independent routes disagree on the b",
              "Pandas4Warning: copy keyword", "DtypeWarning: mixed types", "WARNING: first finding",
              "NOTICE: second finding", "WARNING: V_FE - V_RE is not positive definite",
              "WARNING (quantile_regression): few observations"], got)
check("... and printed lines of code (print(f\"WARNING ...\"), warnings.warn(...), msg = \"...\") and prose without "
      "':' after the label are not", not any("slow" in g or "CAUTION: x" in g or "{msg}" in g or "now says" in g
                                             for g in got), got)
grp = aa.audit(one("Nada.", printed="WARNING: column x1 is constant\nWARNING: column x2 is constant\n"
                                     "WARNING: GARCH(1,1) fit\nWARNING: GARCH(2,1) fit\n"
                                     "WARNING: shift -0.5\nWARNING: shift 0.5\nWARNING: tol 1.2E-05\nWARNING: tol 0.3"))
check("review r1 S3-4: one entry per wording: names and model orders keep their digits (x1, x2, GARCH(1,1), "
      "GARCH(2,1): four entries); signed numbers and E exponents are numbers (two entries)",
      [w["times"] for w in grp["warnings"]] == [1, 1, 1, 1, 2, 2], [(w["text"], w["times"]) for w in grp["warnings"]])
dd = aa.audit(one("O valor 0,9956 e de novo 0,9956.", printed="WARNING: persistence 0.9956 and again 0.9956"))
grp2 = aa.audit(one("Nada.", printed="Warning: the CI reaches 1 (0.9836 to 1.0114)\nWarning: the CI reaches 1 (0.9737 to 1.0033)"))
check("numbers before a parenthesis or a bracket are numbers too (the two CI warnings are one wording)",
      [w["times"] for w in grp2["warnings"]] == [2], grp2["warnings"])
p = transcript([("user", "only request"), ("tool", "Bash", {"command": "python a.py"}, "0.5"), ("text", "Fim 0,5.")])
_ev = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
_ev.insert(1, {"type": "attachment", "message": {"role": "user", "content": [{"type": "text", "text": "file text 0.75"}]}})
p.write_text("\n".join(json.dumps(e) for e in _ev), encoding="utf-8")
a4 = aa.audit(p)
check("an attachment's text is context (an input), not a typed request (no 'requests typed' note)",
      not any("requests typed" in x for x in a4["notes"]), a4["notes"])
check("a number of a warning is listed once even when it appears twice", dd["warnings"][0]["numbers_in_answer"]
      == ["0.9956"], dd["warnings"])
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
      code == 0 and "numbers: no source 1, weak match 0, read 0, input 0, threshold 0, constant 0, year 0, rounded 0, printed 1" in txt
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
bad = TMP / "bad.jsonl"
bad.write_text("\n".join(json.dumps(x) for x in [
    {"type": "user", "message": "a string message"},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": None}]}},
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": "ls"}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "0.5"}]}},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Fim 0,512."}]}}]), encoding="utf-8")
try:
    a = aa.audit(bad)
    fine = [r["number"] for r in a["numbers"]] == ["0,512"]
except Exception as e:  # noqa: BLE001
    fine = repr(e)
check("review r1 S3-5: a string message, a null text and a string input do not stop the audit", fine is True, fine)
empty = TMP / "empty.jsonl"
empty.write_bytes("{\"type\": \"user\"}".encode("utf-16-le"))
err = io.StringIO()
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
    code = aa.main([str(empty)])
check("review r1 S3-5: a file with no event read (UTF-16 without BOM) gives exit code 2 and says so",
      code == 2 and "no event read" in err.getvalue(), (code, err.getvalue()))
t0 = time.time()
aa.arithmetic_signs("x " + "= 1/2 " * 60000, aa.Pool([]))
check("review r1 S3-5: many '=' in one sentence (360 kB) in under 5 s", time.time() - t0 < 5, round(time.time() - t0, 2))
t0 = time.time()
aa.numbers("1 " * 200000)
aa.numbers("1," * 200000)
aa.arithmetic_signs(("≈ " + "1/2 " * 50) * 2000, aa.Pool([]))
check("number reading and the signs do not grow faster than the text (pathological inputs of ~400 kB in under 10 s)",
      time.time() - t0 < 10, round(time.time() - t0, 2))
# ------------------------------------------------------------------ 7. from the mutants of review r1 that survived
check("mixed separators without groups of three are not a number (1.23,4); with them they are (1.234,5)",
      read_("1.23,4 e 1.234,5") == [("1.234,5", [1234.5], 5, False)], read_("1.23,4 e 1.234,5"))
c = classes(one("z de −1,96; 2000% ao ano; em 1850.", printed="ok"))
check("a negative constant is a constant (−1,96); a percent is never a year (2000%); 1850 is not a year",
      c == {"−1,96": "constant", "2000%": "no source", "1850": "no source"}, c)
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py"}, "0.444"), ("text", "Fim: 0,444.")],
               fmt="stream", result="Outro texto 0,555.")
check("with text after the last call, the answer is that text, not the 'result' event", pairs(p) == [("0,444", "printed")],
      pairs(p))
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py"},
                 [{"type": "text", "text": "beta 0.321"}, {"type": "image", "source": {"data": "0.999"}}]),
                ("text", "Beta 0,321 e 0,999.")])
check("in a tool result given as a list, only its text blocks are output (an image's data is not)",
      classes(p) == {"0,321": "printed", "0,999": "no source"}, classes(p))
check("'~=' with an operator is a sign; '<=' and '>=' are not",
      signs("Aqui 0,9^2 ~= 0,81. E 1/2 <= 0,51. E 2/3 >= 0,62.") == [("operator before ~=", "0,81", False)],
      signs("Aqui 0,9^2 ~= 0,81. E 1/2 <= 0,51. E 2/3 >= 0,62."))
check("a line break ends a sentence: an operator on the line before is not in the window (3/4, then = 0,42)",
      signs("Taxa 3/4\nResultado = 0,42") == [], signs("Taxa 3/4\nResultado = 0,42"))
check("'N vezes' does not start inside a word (v2,5 vezes)", signs("Modelo v2,5 vezes.") == [], signs("Modelo v2,5 vezes."))
lab = [w["text"] for w in aa.audit(one("Nada.", printed="XWARNING: not a label\nWARNING: a label"))["warnings"]]
check("a label glued to a word is not a warning (XWARNING:)", lab == ["WARNING: a label"], lab)
blank = aa.audit(one("Nada.", printed="WARNING: first\n\n  action: not its action"))["warnings"]
check("an action line after a blank line is not attached", [w["text"] for w in blank] == ["WARNING: first"], blank)
h1 = aa.audit(one("A persistência é 0,99558.", printed="WARNING: persistence 0.9956"))["warnings"][0]
check("the hint is the same value, not a rounding (0,99558 against 0.9956: none)", h1["numbers_in_answer"] == [], h1)
h2 = aa.audit(one("Cerca de 12,5% dos dias.", printed="WARNING: a share of 0.125 of the days"))["warnings"][0]
check("a percent in the answer passes on the share of a warning (12,5% for 0.125)", h2["numbers_in_answer"] == ["0.125"], h2)
# ------------------------------------------------------------------ 8. review r2
fd = aa.audit(one("Nada.", printed="[{'level': 'warning', 'message': 'coverage 89.8% is below 95%', 'action': 'widen it'}, "
                                     "{'level': 'notice', 'message': \"the model's fit is flat\"}, {'level': 'info', 'message': 'x'}]"))
check("review r2 S2-1: findings printed as dicts are warnings, with their action; an 'info' level is not",
      [w["text"] for w in fd["warnings"]] == ["WARNING: coverage 89.8% is below 95%\naction: widen it",
                                              "NOTICE: the model's fit is flat"], [w["text"] for w in fd["warnings"]])
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py > saida_rob.txt"}, ""),
                ("tool", "Read", {"file_path": "C:\\Users\\Some One\\x\\saida_rob.txt"}, "WARNING: 12 clusters: SEs unreliable"),
                ("tool", "Read", {"file_path": "C:/u/.claude/projects/p/tool-results/b3.txt"}, "NOTICE: from a saved output"),
                ("tool", "Read", {"file_path": "dados_notas.txt"}, "WARNING: a line of a data file"),
                ("tool", "PowerShell", {"command": "py b.py | Out-File -Encoding utf8 C:/x/saida_b.log"}, ""),
                ("tool", "Read", {"file_path": "C:/x/saida_b.log"}, "CAUTION: from Out-File"),
                ("text", "Fim 0,5.")])
check("review r2 S2-1: warnings of a script's output read back (a file a command redirected to; tool-results/) are "
      "listed; those of another file read are not",
      [w["text"] for w in aa.audit(p)["warnings"]] == ["WARNING: 12 clusters: SEs unreliable", "NOTICE: from a saved output",
                                                       "CAUTION: from Out-File"],
      [w["text"] for w in aa.audit(p)["warnings"]])
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python - <<'EOF' > \"$TEMP/o.txt\"\nmu0 = 0.137\nprint(2.413)\nEOF"}, ""),
                ("tool", "Bash", {"command": "cat \"$TEMP/o.txt\""}, "2.413"), ("text", "Com mu0 = 0,137 o valor é 2,413.")])
check("review r2 S2-2: a command that runs Python keeps its code as input even when its output goes to a .txt",
      classes(p) == {"0,137": "input", "2,413": "printed"}, classes(p))
def doc_case(step):
    q = transcript([("user", "go"), step, ("tool", "Bash", {"command": "python a.py"}, "ok"), ("text", "Corte 0,137.")])
    return classes(q)["0,137"]
cases = {"echo to .md": ("tool", "Bash", {"command": "echo 0.137 > resumo.md"}, ""),
         "append to .md": ("tool", "Bash", {"command": "printf '0.137' >> resumo.md"}, ""),
         "tee .md": ("tool", "Bash", {"command": "echo 0.137 | tee resumo.md"}, ""),
         "Out-File": ("tool", "PowerShell", {"command": "'0.137' | Out-File -Encoding utf8 resumo.md"}, ""),
         "Set-Content quoted": ("tool", "PowerShell", {"command": "Set-Content -Path \"resumo.html\" -Value '0.137'"}, ""),
         "Write .MD": ("tool", "Write", {"file_path": "C:/a/RESUMO.MD", "content": "0.137"}, "ok"),
         "Write .rst": ("tool", "Write", {"file_path": "a.rst", "content": "0.137"}, "ok"),
         "Write .tex": ("tool", "Write", {"file_path": "a.tex", "content": "0.137"}, "ok"),
         "Edit .md": ("tool", "Edit", {"file_path": "resumo.md", "old_string": "x", "new_string": "0.137"}, "ok")}
got = {k: doc_case(v) for k, v in cases.items()}
check("review r2 S2-3: every way of writing a document takes it out of the sources (echo, >>, tee, Out-File, "
      "Set-Content with quotes, Write in capitals, .rst, .tex, Edit)", set(got.values()) == {"no source"}, got)
kept = {k: doc_case(v) for k, v in {
    "Write .csv": ("tool", "Write", {"file_path": "dados.csv", "content": "0.137"}, "ok"),
    "Write .md.py": ("tool", "Write", {"file_path": "a.md.py", "content": "c = 0.137"}, "ok"),
    "redirect to .csv": ("tool", "Bash", {"command": "echo 0.137 > out.csv"}, "")}.items()}
check("... and data and code stay sources (Write dados.csv, Write a.md.py, a redirect to .csv)",
      set(kept.values()) == {"input"}, kept)
c = classes(one("Taxa 0,25.", printed="r 0.25", code="r = 0.25"))
check("review r2 S2-3: an input with 2 significant digits that a printed value matches is a weak match (0,25)",
      c == {"0,25": "weak match"}, c)
check("review r2 S2-3: 0,00 has 1 significant digit (not 0)", read_("0,00") == [("0,00", [0.0], 1, False)], read_("0,00"))
def n_requests(*msgs, meta=()):
    steps = [("user", m) for m in msgs] + [("tool", "Bash", {"command": "python a.py"}, "ok"), ("text", "Fim.")]
    q = transcript(steps)
    if meta:
        ev = [json.loads(x) for x in q.read_text(encoding="utf-8").splitlines()]
        for i in meta:
            ev[i]["isMeta"] = True
        q.write_text("\n".join(json.dumps(e) for e in ev), encoding="utf-8")
    return aa.parts(q)["requests"]
inj = {"skill text": n_requests("pedido", "Base directory for this skill: /x"),
       "skill text as isMeta": n_requests("pedido", "Texto qualquer da skill", meta=(1,)),
       "/clear": n_requests("pedido", "<command-name>/clear</command-name>"),
       "local command": n_requests("pedido", "<local-command-stdout>ok</local-command-stdout>"),
       "system reminder": n_requests("pedido", "<system-reminder>x</system-reminder>"),
       "caveat": n_requests("pedido", "Caveat: the messages below were generated"),
       "interrupted": n_requests("pedido", "[Request interrupted by user]"),
       "! command": n_requests("pedido", "<bash-input>ls</bash-input>", "<bash-stdout>a</bash-stdout>"),
       "notification after a line break": n_requests("pedido", "\n<task-notification>x</task-notification>"),
       "blank": n_requests("pedido", "   ")}
check("review r2 S3-2: none of the injected texts counts as a typed request (one request each)",
      set(inj.values()) == {1}, inj)
check("... and the arguments of a /command do (two requests)",
      n_requests("pedido", "<command-name>/econometrics</command-name><command-args>analise isto</command-args>") == 2)
lines = ("[\"WARNING: the model's fit\"]\n"
         "    lines.append(\"NOTICE: x\")\n"
         "    yield f\"CAUTION: y\"\n"
         "# WARNING: a comment\n"
         "    print(\"WARNING: plain print\")\n"
         "{'note': 'WARNING: a printed dict'}\n"
         "WARNING : spaced colon\n"
         "| WARNING: | nenhum |\n"
         "WARNING: none\n"
         "**WARNING:** in bold in a printed summary\n"
         "Warning: WARNING: EGARCH with 400 returns\n")
got = [w["text"] for w in aa.audit(one("Nada.", printed=lines))["warnings"]]
check("review r2 S2-3/S3-3/S3-7: a quoted label with an apostrophe, a printed dict, a spaced colon and one entry for "
      "a line with two labels are warnings; append(, yield f\", a comment, print(, a table cell, 'none' and a bold "
      "label are not", got == ["WARNING: the model's fit", "WARNING: a printed dict", "WARNING : spaced colon",
                               "Warning: WARNING: EGARCH with 400 returns"], got)
g3 = aa.audit(one("Nada.", printed="WARNING: slow call 500ms\nWARNING: slow call 600ms\nWARNING: ratio 1.5x\nWARNING: ratio 2x"))
check("review r2 S3-7: a number with a unit glued to it is a number in the wording (500ms and 600ms one entry; 1.5x "
      "and 2x one entry)", [w["times"] for w in g3["warnings"]] == [2, 2], [(w["text"], w["times"]) for w in g3["warnings"]])
check("review r2 S3-4: IC(0,21, 0,43), exp(8,46) and média(2,35) are numbers; SARIMA(1,1,1) is not",
      [n[0] for n in read_("IC(0,21, 0,43), exp(8,46), média(2,35), SARIMA(1,1,1)")] == ["0,21", "0,43", "8,46", "2,35"],
      read_("IC(0,21, 0,43), exp(8,46), média(2,35), SARIMA(1,1,1)"))
check("review r2 S2-3: thousands with a no-break space and a narrow no-break space (1\u00a0475, 1\u202f475)",
      [n[1] for n in read_("1\u00a0475 e 1\u202f475")] == [[1475.0], [1475.0]], read_("1\u00a0475 e 1\u202f475"))
check("review r2 S2-3: '1.8x larger' is a sign", signs("It is 1.8x larger.") == [("times", "1.8", False)],
      signs("It is 1.8x larger."))
check("review r2 S3-5: an exponent beyond a double is not a number (1×10^400, 2e-400)", read_("1×10^400 e 2e-400") == [],
      read_("1×10^400 e 2e-400"))
odd = TMP / "odd.jsonl"
odd.write_text("\n".join(json.dumps(x) for x in [
    {"type": ["user"], "message": {"content": "x"}},
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": ["t1"], "name": "Bash", "input": {"command": "ls"}}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": ["t1"], "content": "0.5"}]}},
    {"type": "result", "result": {"not": "text"}},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Fim 0,512."}]}}]), encoding="utf-8")
try:
    ok_odd = [r["number"] for r in aa.audit(odd)["numbers"]] == ["0,512"]
except Exception as e:  # noqa: BLE001
    ok_odd = repr(e)
check("review r2 S3-5: a type, an id and a tool_use_id given as lists and a result that is not text do not stop the "
      "audit", ok_odd is True, ok_odd)
_real_audit = aa.audit
aa.audit = lambda t, all_text=False: (_ for _ in ()).throw(RuntimeError("boom")) if "odd" in str(t) else _real_audit(t, all_text)
err = io.StringIO()
with contextlib.redirect_stdout(io.StringIO()) as out_, contextlib.redirect_stderr(err):
    try:
        code = aa.main([str(odd), str(one("Valor 0,285.", printed="0.285"))])
    except Exception as e:  # noqa: BLE001
        code = repr(e)
aa.audit = _real_audit
check("review r2 S3-5: an unexpected error in one file gives exit code 2 and the other files are still audited",
      code == 2 and "cannot read" in err.getvalue() and "rounded 0, printed 1" in out_.getvalue(), (code, err.getvalue()))
check("review r2 S2-3: a quoted target in a bash redirect is a document (echo 0.137 > \"resumo.md\")",
      doc_case(("tool", "Bash", {"command": "echo 0.137 > \"resumo.md\""}, "")) == "no source")
tl = [w["text"] for w in aa.audit(one("Nada.", printed="{'w': 'WARNING: {n} rows dropped'}\n"
                                                      "[\"WARNING: first\", \"NOTICE: second\"]\n"
                                                      "WARNING: AR(1) fit\nWARNING: AR(2) fit"))["warnings"]]
check("review r2 S2-3: a quoted text template (\"WARNING: {n} rows\") is not a warning; two double-quoted warnings on "
      "one line are two; AR(1) and AR(2) are different wordings",
      tl == ["WARNING: first", "NOTICE: second", "WARNING: AR(1) fit", "WARNING: AR(2) fit"], tl)
p = transcript([("user", "go"), ("tool", "Bash", {"command": "python a.py"}, "0.5")], fmt="stream", result=None)
_ev = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
_ev[-1]["result"] = {"not": "text"}
p.write_text("\n".join(json.dumps(e) for e in _ev), encoding="utf-8")
try:
    _r = aa.audit(p)
    ok_res = _r["answer_chars"] == 0 and any("no final answer" in x for x in _r["notes"])
except Exception as e:  # noqa: BLE001
    ok_res = repr(e)
check("a 'result' that is not text, with no text after the last call, is no answer (not a crash)", ok_res is True, ok_res)
p = transcript([("user", "go"), ("text", "a" * 20), ("tool", "Bash", {"command": "python a.py"}, "0.5"),
                ("text", "b" * 20)])
check("the 'longer text before' note needs a strictly longer text (20 and 20: no note); with --all-text there is none",
      not any("longer" in x for x in aa.audit(p)["notes"])
      and not any("longer" in x for x in aa.audit(transcript([("user", "go"), ("text", "a" * 30),
                                                              ("tool", "Bash", {"command": "x"}, "1"), ("text", "b")]),
                                                   all_text=True)["notes"]))
check("the chance rates in the code are the ones the docstring states (same-form replacement, review r1 S2-1)",
      aa.EXACT_CHANCE == {1: "60%", 2: "28%"} and aa.ROUND_CHANCE == {1: "73%", 2: "49%", 3: "6%"}
      and "60%, 28%, 3%\n                     and 0%" in aa.__doc__ and "73%, 49%, 6% and 1%" in aa.__doc__)

# ------------------------------------------------------------------ 7. v2.12.25
def cls(answer, printed="", **kw):
    """number text -> class; an exception is a failed check, not a crash of the file (the message is returned)."""
    try:
        return classes(one(answer, printed=printed, **kw))
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def signs(answer, printed=""):
    try:
        return [(s_["kind"], s_["number"]) for s_ in aa.audit(one(answer, printed=printed))["arithmetic"]]
    except Exception as e:  # noqa: BLE001
        return [("error", repr(e))]


check("v2.12.25: two printed numbers one space apart, the second with three digits before its point, are also the "
      "two numbers (a table row 'novo 90 164.13 31.54'): 164,13 is printed and 90 matches; the reading with a "
      "thousands separator is kept (90.164,13 is printed too)",
      cls("O novo teve média 164,13 em 90 casos.", "novo 90 164.13 31.54") == {"164,13": "printed", "90": "weak match"}
      and cls("Total de 90.164,13.", "novo 90 164.13 31.54") == {"90.164,13": "printed"},
      (cls("O novo teve média 164,13 em 90 casos.", "novo 90 164.13 31.54"), cls("Total de 90.164,13.", "novo 90 164.13 31.54")))
check("v2.12.25: only a plain space is split: with a thin space (1 475) 475 has no source; with a plain one "
      "(1 475) it is printed, and 1.475 is printed in both",
      cls("Foram 475 e 1.475.", "total 1 475") == {"475": "no source", "1.475": "printed"}
      and cls("Foram 475 e 1.475.", "total 1 475") == {"475": "printed", "1.475": "printed"},
      (cls("Foram 475 e 1.475.", "total 1 475"), cls("Foram 475 e 1.475.", "total 1 475")))
check("v2.12.25: a currency sign or bold marks between the operator and the number do not hide the sign of "
      "arithmetic (2.000 × R$ 16,13 ≈ **R$ 32.300**; **2.000** × **16,13** ≈ 32.300)",
      signs("Estimativa: 2.000 × R$ 16,13 ≈ **R$ 32.300** por mês.", "16.13") == [("operator before ≈", "32.300")]
      and signs("Estimativa: **2.000** × **16,13** ≈ 32.300 por mês.", "16.13") == [("operator before ≈", "32.300")],
      (signs("Estimativa: 2.000 × R$ 16,13 ≈ **R$ 32.300** por mês.", "16.13"),
       signs("Estimativa: **2.000** × **16,13** ≈ 32.300 por mês.", "16.13")))
check("v2.12.25: the same sentence is no sign when a printed value rounds to the number at its last digit that is "
      "not zero (32268.67 printed), and a sentence with no operator is none (R$ 16,13 ≈ R$ 16,10)",
      signs("Estimativa: 2.000 × R$ 16,13 ≈ **R$ 32.300** por mês.", "16.13 32268.67") == []
      and signs("O ganho é R$ 16,13 ≈ R$ 16,10 por caso.", "5.5") == [],
      (signs("Estimativa: 2.000 × R$ 16,13 ≈ **R$ 32.300** por mês.", "16.13 32268.67"),
       signs("O ganho é R$ 16,13 ≈ R$ 16,10 por caso.", "5.5")))
check("v2.12.25: a whole number ending in zeros, with 2 or 3 significant digits, is a rounding at its last digit "
      "that is not zero: 32.300 for 32269 and 51.000 for 50982 are weak matches; just outside the half unit "
      "(32351; 51501) they have no source, just inside (32349; 50501) they match",
      cls("Ganho de 32.300 e teto de 51.000.", "32269 50982") == {"32.300": "weak match", "51.000": "weak match"}
      and cls("Ganho de 32.300 e teto de 51.000.", "32351 51501") == {"32.300": "no source", "51.000": "no source"}
      and cls("Ganho de 32.300 e teto de 51.000.", "32349 50501") == {"32.300": "weak match", "51.000": "weak match"},
      (cls("Ganho de 32.300 e teto de 51.000.", "32269 50982"), cls("Ganho de 32.300 e teto de 51.000.", "32351 51501"),
       cls("Ganho de 32.300 e teto de 51.000.", "32349 50501")))
check("v2.12.25: with one significant digit a number is compared as written (2.000 and 300 have no source next to "
      "1800 and 340 printed, and match 2000 and 300); with 4 digits the rounding at the tens is a strong one "
      "(32.270 for 32268.67: rounded)",
      cls("Foram 2.000 casos e 300 lojas.", "1800 340") == {"2.000": "no source", "300": "no source"}
      and cls("Foram 2.000 casos e 300 lojas.", "2000 300") == {"2.000": "weak match", "300": "weak match"}
      and cls("Ganho de 32.270.", "32268.67") == {"32.270": "rounded"},
      (cls("Foram 2.000 casos e 300 lojas.", "1800 340"), cls("Foram 2.000 casos e 300 lojas.", "2000 300"),
       cls("Ganho de 32.270.", "32268.67")))
check("v2.12.25: 'mil' after a number gives a second reading: R$ 32,3 mil matches 32268.67 (to the hundred) and is "
      "printed when the script prints 32.3 (thousands); 32400 is outside; 1,5 milhão matches 1512345 and 3,2 bilhões "
      "3187654321; a word that "
      "only starts with mil does not scale (12 milímetros next to 12400: no source)",
      cls("Ganho de R$ 32,3 mil.", "32268.67") == {"32,3": "weak match"}
      and cls("Ganho de R$ 32,3 mil.", "ganho (R$ mil) 32.3") == {"32,3": "printed"}
      and cls("Ganho de R$ 32,3 mil.", "32400") == {"32,3": "no source"}
      and cls("Cerca de 1,5 milhão.", "1512345") == {"1,5": "weak match"}
      and cls("Ativos de 3,2 bilhões.", "3187654321") == {"3,2": "weak match"}
      and cls("Folga de 12 milímetros.", "12400") == {"12": "no source"},
      (cls("Ganho de R$ 32,3 mil.", "32268.67"), cls("Ganho de R$ 32,3 mil.", "ganho (R$ mil) 32.3"),
       cls("Ganho de R$ 32,3 mil.", "32400"), cls("Cerca de 1,5 milhão.", "1512345"),
       cls("Ativos de 3,2 bilhões.", "3187654321"),
       cls("Folga de 12 milímetros.", "12400")))
check("v2.12.25: a conventional level right after <, >, ≤ or ≥ is a threshold (p < 0,001; p < **0,001**; p > 0,05; "
      "p ≤ 1%), whatever was printed",
      cls("Rejeita (p < 0,001).", "p-value 3.2e-07") == {"0,001": "threshold"}
      and cls("Rejeita (p < **0,001**).", "p-value 3.2e-07") == {"0,001": "threshold"}
      and cls("Não rejeita (p > 0,05).", "p-value 0.4312") == {"0,05": "threshold"}
      and cls("Rejeita (p ≤ 1%).", "p-value 3.2e-07") == {"1%": "threshold"},
      (cls("Rejeita (p < 0,001).", "p-value 3.2e-07"), cls("Rejeita (p < **0,001**).", "p-value 3.2e-07"),
       cls("Não rejeita (p > 0,05).", "p-value 0.4312"), cls("Rejeita (p ≤ 1%).", "p-value 3.2e-07")))
check("v2.12.25: not a threshold: the same number after '=' (no source), a level that is not conventional "
      "(p < 0,003: no source), a comparison sign with a word between (p < de 0,001), and a printed value keeps its "
      "class (p < 0,0412 printed: printed)",
      cls("Rejeita (p = 0,001).", "p-value 3.2e-07") == {"0,001": "no source"}
      and cls("Rejeita (p < 0,003).", "p-value 3.2e-07") == {"0,003": "no source"}
      and cls("Rejeita (p < de 0,001).", "p-value 3.2e-07") == {"0,001": "no source"}
      and cls("Rejeita (p < 0,0412).", "p-value 0.0412") == {"0,0412": "printed"},
      (cls("Rejeita (p = 0,001).", "p-value 3.2e-07"), cls("Rejeita (p < 0,003).", "p-value 3.2e-07"),
       cls("Rejeita (p < de 0,001).", "p-value 3.2e-07"), cls("Rejeita (p < 0,0412).", "p-value 0.0412")))
check("v2.12.25: a count of repetitions is not arithmetic (Reamostrei 2.000 vezes; I drew 10,000 times); the same "
      "form before a comparison is (1.475 vezes maior; 2.000 vezes mais), and a decimal ratio is (1,74 vez)",
      signs("Reamostrei os dias 2.000 vezes.", "0.5") == [] and signs("I drew the sample 10,000 times.", "0.5") == []
      and signs("O efeito é 1.475 vezes maior.", "0.5") == [("times", "1.475")]
      and signs("Isso é 2.000 vezes mais do que antes.", "0.5") == [("times", "2.000")]
      and signs("O efeito é 1,74 vez o erro.", "0.5") == [("times", "1,74")],
      (signs("Reamostrei os dias 2.000 vezes.", "0.5"), signs("I drew the sample 10,000 times.", "0.5"),
       signs("O efeito é 1.475 vezes maior.", "0.5"), signs("Isso é 2.000 vezes mais do que antes.", "0.5"),
       signs("O efeito é 1,74 vez o erro.", "0.5")))
check("v2.12.25: a unit after a slash does not hide a number (R$ 32,269/mês is read, in the answer and in the "
      "output: 32.300 becomes a weak match); a digit after a slash still does (3/12, 50/50, 02/01/2018)",
      [r_[0] for r_ in read_("R$ 32,269/mês e 3/12 e 50/50 em 02/01/2018, a 5,5 km/h")] == ["32,269", "5,5"]
      and cls("Ganho de 32.300 por mês.", "Receita adicional: R$ 32,269/mês") == {"32.300": "weak match"},
      (read_("R$ 32,269/mês e 3/12 e 50/50 em 02/01/2018, a 5,5 km/h"),
       cls("Ganho de 32.300 por mês.", "Receita adicional: R$ 32,269/mês")))
check("v2.12.25: the class 'threshold' is in the report's order, and the docstring states the chance rates measured "
      "for whole numbers ending in zeros",
      "threshold" in aa.ORDER and aa.ZEROS_FROM == 2
      and "19% of cases with 2 significant digits and 7% to 9% with 3" in aa.__doc__)

# ---- review r1 of v2.12.25: one case for each variant the docstring names, and the three corrections it asked for ----
check("v2.12.25 (r1) scale words, each one alone: thousand, million and billion in English; milhões and bilhão; "
      "capital letters; billion is not million (3.2 billion next to 3187654 has no source); a scale word after a "
      "percentage does not scale (12% mil next to 12400: no source)",
      cls("About 32.3 thousand.", "32268.67") == {"32.3": "weak match"}
      and cls("About 1.5 million.", "1512345") == {"1.5": "weak match"}
      and cls("Assets of 3.2 billion.", "3187654321") == {"3.2": "weak match"}
      and cls("Assets of 3.2 billion.", "3187654") == {"3.2": "no source"}
      and cls("Cerca de 2,4 milhões.", "2412345") == {"2,4": "weak match"}
      and cls("Cerca de 1,2 bilhão.", "1187654321") == {"1,2": "weak match"}
      and cls("Cerca de 1,2 BILHÃO.", "1187654321") == {"1,2": "weak match"}
      and cls("Cresceu 12% mil clientes a mais.", "12400") == {"12%": "no source"},
      (cls("About 32.3 thousand.", "32268.67"), cls("Assets of 3.2 billion.", "3187654"),
       cls("Cerca de 2,4 milhões.", "2412345"), cls("Cresceu 12% mil clientes a mais.", "12400")))
check("v2.12.25 (r1) each currency sign and each bold mark between the operator and the number, alone: US$, €, £, $ "
      "and __ leave the sign of arithmetic",
      all(signs(f"Total: 2.000 × {c} 16,13 ≈ {c} 32.300.", "16.13") == [("operator before ≈", "32.300")]
          for c in ("US$", "€", "£", "$", "R$"))
      and signs("Total: __2.000__ × __16,13__ ≈ 32.300.", "16.13") == [("operator before ≈", "32.300")],
      [signs(f"Total: 2.000 × {c} 16,13 ≈ {c} 32.300.", "16.13") for c in ("US$", "€", "£", "$", "R$")])
check("v2.12.25 (r1) thresholds, each level and sign alone: 0,1, 0,005 and 0,0001; ≥ and <=; and a threshold comes "
      "before a weak match (p < 0,05 with 0.05 printed is a threshold)",
      cls("Rejeita (p < 0,1).", "p 3e-07") == {"0,1": "threshold"}
      and cls("Rejeita (p < 0,005).", "p 3e-07") == {"0,005": "threshold"}
      and cls("Rejeita (p < 0,0001).", "p 3e-07") == {"0,0001": "threshold"}
      and cls("Poder ≥ 0,1 aqui.", "p 3e-07") == {"0,1": "threshold"}
      and cls("Rejeita (p <= 0,01).", "p 3e-07") == {"0,01": "threshold"}
      and cls("Rejeita (p < 0,05).", "alpha 0.05") == {"0,05": "threshold"},
      (cls("Rejeita (p < 0,1).", "p 3e-07"), cls("Poder ≥ 0,1 aqui.", "p 3e-07"), cls("Rejeita (p < 0,05).", "alpha 0.05")))
check("v2.12.25 (r1) not a comparison: an arrow (=> 0,05; -> 0,01), a doubled sign (>> 0,01) and a Markdown quote at "
      "the start of a line or of the answer (> 0,05 é o nível) leave the number with no source",
      cls("Logo => 0,05 no fim.", "p 3e-07") == {"0,05": "no source"}
      and cls("Passa -> 0,01 depois.", "p 3e-07") == {"0,01": "no source"}
      and cls("Muito >> 0,01 aqui.", "p 3e-07") == {"0,01": "no source"}
      and cls("Texto.\n> 0,05 é o nível usual.", "p 3e-07") == {"0,05": "no source"}
      and cls("> 0,05 é o nível usual.", "p 3e-07") == {"0,05": "no source"},
      (cls("Logo => 0,05 no fim.", "p 3e-07"), cls("Muito >> 0,01 aqui.", "p 3e-07"),
       cls("Texto.\n> 0,05 é o nível usual.", "p 3e-07")))
_th = aa.report(aa.audit(one("Em > 10% dos casos o erro passa do limite.", printed="p 3e-07")))
check("v2.12.25 (r1) the sign is not read for what it compares: 'em > 10% dos casos' is a threshold, and the report "
      "lists the thresholds with their context so that the reader sees it",
      cls("Em > 10% dos casos o erro passa do limite.", "p 3e-07") == {"10%": "threshold"}
      and "-- thresholds (1)" in _th and "10%" in _th.split("-- thresholds (1)", 1)[1].split("\n-- ", 1)[0],
      _th[-400:])
check("v2.12.25 (r1) a percentage that ends in zero is compared as written: 120% has no source next to 1.17 and "
      "117.4 and matches 1.2; the whole number 120 is still the rounding of 117",
      cls("Alta de 120%.", "1.17") == {"120%": "no source"} and cls("Alta de 120%.", "117.4") == {"120%": "no source"}
      and cls("Alta de 120%.", "1.2") == {"120%": "weak match"} and cls("Foram 120 casos.", "117") == {"120": "weak match"},
      (cls("Alta de 120%.", "1.17"), cls("Alta de 120%.", "117.4"), cls("Alta de 120%.", "1.2")))
check("v2.12.25 (r1, r2) 'N.NNN vezes' is a ratio, and a sign, when what it is compared with follows: 1.475 vezes o do "
      "ano anterior, 2.500 vezes acima do limite, 2.000 vezes maior, 3.000 vezes pior, 2.000 vezes esse valor, 2.000 "
      "vezes e meia o valor, 2.000 vezes superior, 1,200 times the baseline, 1,200 times what it was, 2,000 times "
      "larger, 2,000 times faster, 2,000 times its value",
      signs("Foi 1.475 vezes o do ano anterior.", "0.5") == [("times", "1.475")]
      and signs("Ficou 2.500 vezes acima do limite.", "0.5") == [("times", "2.500")]
      and signs("É 2.000 vezes maior.", "0.5") == [("times", "2.000")]
      and signs("É 3.000 vezes pior.", "0.5") == [("times", "3.000")]
      and signs("O risco é 2.000 vezes esse valor.", "0.5") == [("times", "2.000")]
      and signs("É 2.000 vezes e meia o valor.", "0.5") == [("times", "2.000")]
      and signs("É 2.000 vezes superior.", "0.5") == [("times", "2.000")]
      and signs("It is 1,200 times the baseline.", "0.5") == [("times", "1,200")]
      and signs("It is 1,200 times what it was.", "0.5") == [("times", "1,200")]
      and signs("It is 2,000 times larger.", "0.5") == [("times", "2,000")]
      and signs("It is 2,000 times faster.", "0.5") == [("times", "2,000")]
      and signs("It is 2,000 times its value.", "0.5") == [("times", "2,000")],
      (signs("Foi 1.475 vezes o do ano anterior.", "0.5"), signs("É 2.000 vezes maior.", "0.5"),
       signs("É 3.000 vezes pior.", "0.5"), signs("It is 2,000 times faster.", "0.5")))
check("v2.12.25 (r1, r2) a count of repetitions is not a sign, in whole hundreds or not, with an article and a noun "
      "after it or not: 2.500 vezes at the end of a sentence, 4.999 vezes (the default of permutation_test), 9.999 "
      "vezes os resíduos, 2.000 vezes os blocos, 5.000 vezes o processo gerador, 2.000 vezes a amostra, 10,000 "
      "times with replacement, 2,000 times a typical draw, 1.250 vezes",
      signs("Reamostrei 2.500 vezes.", "0.5") == [] and signs("Permutei 4.999 vezes.", "0.5") == []
      and signs("Sorteei 9.999 vezes os resíduos.", "0.5") == [] and signs("Sorteei 2.000 vezes os blocos.", "0.5") == []
      and signs("Simulei 5.000 vezes o processo gerador.", "0.5") == []
      and signs("Reamostrei 2.000 vezes a amostra.", "0.5") == []
      and signs("I drew 10,000 times with replacement.", "0.5") == []
      and signs("I drew 2,000 times a typical sample.", "0.5") == [] and signs("Rodei 1.250 vezes.", "0.5") == [],
      (signs("Permutei 4.999 vezes.", "0.5"), signs("Sorteei 2.000 vezes os blocos.", "0.5"),
       signs("I drew 2,000 times a typical sample.", "0.5")))
check("v2.12.25 (r2) what the count rule does not see, kept here so that the limit is read as one: an article and a "
      "noun after a ratio (1.500 vezes o desvio-padrão) and a ratio at the end of a sentence (the ratio is 1.475 "
      "times) give no sign; the number is still listed, with no source",
      signs("São 1.500 vezes o desvio-padrão.", "0.5") == [] and signs("The ratio is 1.475 times.", "0.5") == []
      and cls("São 1.500 vezes o desvio-padrão.", "0.5") == {"1.500": "no source"},
      (signs("São 1.500 vezes o desvio-padrão.", "0.5"), cls("São 1.500 vezes o desvio-padrão.", "0.5")))
check("v2.12.25 (r2) a comparison sign in its usual forms is read: glued to the letter (p<0,05), in parentheses "
      "((< 0,05)), >= and <=, in a table cell, at the start of the answer and of a line for <, ≤ and ≥, and '=<' "
      "as a way to write ≤",
      cls("Rejeita, p<0,05 aqui.", "p 3e-07") == {"0,05": "threshold"}
      and cls("Rejeita (< 0,05) aqui.", "p 3e-07") == {"0,05": "threshold"}
      and cls("Poder >= 0,1 aqui.", "p 3e-07") == {"0,1": "threshold"}
      and cls("| p | < 0,01 |", "p 3e-07") == {"0,01": "threshold"}
      and cls("< 0,05 em todos os testes.", "p 3e-07") == {"0,05": "threshold"}
      and cls("O p-valor ficou\n< 0,05 nos três.", "p 3e-07") == {"0,05": "threshold"}
      and cls("≤0,01 nos três.", "p 3e-07") == {"0,01": "threshold"}
      and cls("O poder ficou\n≥ 0,1 aqui.", "p 3e-07") == {"0,1": "threshold"}
      and cls("Rejeita, p=<0,001 aqui.", "p 3e-07") == {"0,001": "threshold"},
      (cls("Rejeita, p<0,05 aqui.", "p 3e-07"), cls("< 0,05 em todos os testes.", "p 3e-07"),
       cls("O p-valor ficou\n< 0,05 nos três.", "p 3e-07"), cls("Rejeita, p=<0,001 aqui.", "p 3e-07")))
check("v2.12.25 (r2) not a comparison with a level: a doubled '<' (p << 0,01) and the '>' that closes an HTML tag "
      "(nível<br>0,05; <td>0,05</td>; <strong>0,05</strong>)",
      cls("Aqui p << 0,01 de longe.", "p 3e-07") == {"0,01": "no source"}
      and cls("O nível<br>0,05 é o usual.", "p 3e-07") == {"0,05": "no source"}
      and cls("<td>0,05</td>", "p 3e-07") == {"0,05": "no source"}
      and cls("O nível <strong>0,05</strong> é o usual.", "p 3e-07") == {"0,05": "no source"},
      (cls("Aqui p << 0,01 de longe.", "p 3e-07"), cls("O nível<br>0,05 é o usual.", "p 3e-07"),
       cls("O nível <strong>0,05</strong> é o usual.", "p 3e-07")))
_a2 = aa.audit(one("O efeito de 37,25 unidades é significativo (p < 0,01) e vale em > 10% dos casos.", printed="p 3e-07"))
_t2 = aa.report(_a2)
_sec = _t2.split("-- thresholds (", 1)[1].split("\n-- ", 1)[0] if "-- thresholds (" in _t2 else ""
check("v2.12.25 (r2) the report's section of thresholds has the count of the class in its header, one row for each "
      "threshold with the sentence around it, and no other number: with 37,25 (no source), p < 0,01 and > 10% in the "
      "answer, the section says 2, has the two rows with their context and not 37,25 (the first version of this "
      "check had one number and passed without context; the second was a lambda that this file's check() does not "
      "call, so it passed whatever the report said: found by running the review's mutants again)",
      _a2["counts"]["threshold"] == 2 and _sec.startswith("2): ")
      and len([ln for ln in _sec.splitlines()[1:] if ln.strip()]) == 2
      and any("0,01" in ln and "significativo" in ln for ln in _sec.splitlines()[1:])
      and any("10%" in ln and "dos casos" in ln for ln in _sec.splitlines()[1:])
      and "37,25" not in "\n".join(ln.split("|", 1)[0] for ln in _sec.splitlines()[1:])
      and "37,25" in _t2.split("-- thresholds (", 1)[0] + _t2.split("-- thresholds (", 1)[1].split("\n-- ", 1)[1],
      _sec[:600])
check("v2.12.25 (r2) a percentage of any size is compared as written (1.200% next to 11,7 and 1170 has no source); "
      "'120 por cento' in words is read as the whole number 120 and is still the rounding of 117 (a limit, said in "
      "the docstring)",
      cls("Alta de 1.200%.", "11.7") == {"1.200%": "no source"} and cls("Alta de 1.200%.", "1170") == {"1.200%": "no source"}
      and cls("Alta de 120 por cento.", "117") == {"120": "weak match"},
      (cls("Alta de 1.200%.", "11.7"), cls("Alta de 1.200%.", "1170"), cls("Alta de 120 por cento.", "117")))

# ------------------------------------------------------------------ 8. v2.12.33: rounded again from a number that ends in a 5
def ties(answer, printed):
    return [(t["number"], t["printed"], t["side"]) for t in aa.audit(one(answer, printed))["ties"]]


for release, answer, printed, want in (
        ("v2.12.24", "Intervalo de +0,9 a +10,3 p.p.", "Newcombe 5.62 0.95 10.28", ("+0,9", 0.95, "not told")),
        ("v2.12.25", "Subiu 6,8 p.p. (IC 95%: +4,71 a +8,7).", "top10pct 0.0683 0.0103 0.0471 0.0865", ("+8,7", 0.0865, "not told")),
        ("v2.12.26 to v2.12.29", "A conta simples dá +0,73.", "lp 0.725 0.130", ("+0,73", 0.725, "not told")),
        ("v2.12.31", "Wilson: 75,7% a 100%.", "95% CI [0.7575, 1]", ("75,7%", 0.7575, "not told"))):
    _g = ties(answer, printed)
    check(f"v2.12.33 the answer of {release} is listed with the printed number it was rounded from", _g == [want], _g)
for what, answer, printed, want in (
        ("a longer printed value on the other side: the last digit looks wrong", "Dá 0,73.", "0.725\n0.72482", [("0,73", 0.725, "wrong")]),
        ("... on the same side: it looks right", "Dá 0,72.", "0.725\n0.72482", [("0,72", 0.725, "right")]),
        ("... on both sides: not told", "Dá 0,73.", "0.725\n0.72482\n0.72513", [("0,73", 0.725, "not told")]),
        ("a value that does not round to the printed one says nothing (0.7244)", "Dá 0,73.", "0.725\n0.7244", [("0,73", 0.725, "not told")]),
        ("the side below is seen too, and a negative number", "Dá −0,72.", "-0.725", [("−0,72", 0.725, "not told")]),
        ("printed as the answer writes it: not listed", "Dá 0,73.", "0.725\n0.73", []),
        ("a printed number that is not halfway: not listed", "Dá 0,73.", "0.7251", []),
        ("listed once when the answer repeats it", "Dá 0,73. Repito: 0,73.", "0.725", [("0,73", 0.725, "not told")]),
        ("a percentage with its sign against the share (60,5% for 0.6045)", "Vai de 60,5%.", "0.6045", [("60,5%", 0.6045, "not told")]),
        ("a number with a source is not tried as a percentage without its sign (12,3 rounds 12.31; 0.1235 is another number)", "Dá 12,3.",
         "12.31\n0.1235", []),
        ("the longer value is on the other side and another printed value rounds to the answer's: still wrong (3,9 p.p. for 0.0387255 is "
         "right, 73,8% for 0.7374919 is not, and the outputs look the same)", "O efeito observado, 3,9 p.p.", "0.0387255\n0.0385\n0.0384983",
         [("3,9 p.p.", 0.0385, "wrong")]),
        ("... the error of request R1, with the limit of another method next to it (0.7376)", "De 61,6% a 73,8%.",
         "95% CI [0.61646, 0.7375]\nagresti_coull 0.6164 0.7376\n0.7374919", [("73,8%", 0.7375, "wrong")]),
        ("the longer value printed as a share tells the side of a percentage (61.65 and 0.61646)", "De 61,6%.", "61.65%\n0.61646",
         [("61,6%", 61.65, "right")]),
        ("... and the longer value printed as a percentage that of a share, with its sign or without", "Dá 0,73 e 0,43.",
         "0.725\n72.482\n0.425\n42.482%", [("0,73", 0.725, "wrong"), ("0,43", 0.425, "wrong")]),
        ("a whole printed number is a count or a year: not listed (130 next to 125, 2030 next to 2025)", "Foram 130 em 2030.", "125\n2025", []),
        ("... but it is when a longer value is printed next to it (12250 and 12249.6)", "Foram 12,3 mil.", "12250\n12249.6", [("12,3", 12250.0, "wrong")]),
        ("a printed 12.25 is not whole", "Dá 12,3.", "12.25", [("12,3", 12.25, "not told")]),
        ("a longer value a hundred times the printed one, above 1 and without a sign", "Dá 1,3.", "1.25\n124.96", [("1,3", 1.25, "wrong")]),
        ("... and a thousand times is another quantity", "Dá 0,73.", "0.725\n724.82", [("0,73", 0.725, "not told")]),
        ("a printed number that is only near halfway (0.725004) is not the tie", "Dá 0,72.", "0.725004", []),
        ("a longer value 0.0004 from the tie still tells the side", "Dá 0,73.", "0.725\n0.7254", [("0,73", 0.725, "right")]),
        ("the wrong ones come first", "Dá 0,42 e 0,73.", "0.425\n0.42481\n0.725\n0.72482", [("0,73", 0.725, "wrong"), ("0,42", 0.425, "right")])):
    _g = ties(answer, printed)
    check("v2.12.33 " + what, _g == want, _g)
_r = aa.report(aa.audit(one("Dá 0,73 e 0,42.", "0.725\n0.72482\n0.425")))
_s = _r.split("-- numbers rounded again from a printed number that ends in a 5 (", 1)[-1].split("\n\n", 1)[0]
check("v2.12.33 the report has the section, with the count, the printed number, the side and the longer value",
      _s.startswith("2): ") and "0,73  from 0.725: the last digit looks wrong (also printed: 0.72482)  | ..." in _s
      and "0,42  from 0.425: no printed value tells the side  | ..." in _s, _s)
_a = aa.audit(one("Aqui vem 0,73 no fim.", "0.725\n0.72481\n0.72482\n0.72483\n0.72484"))
check("v2.12.33 ... with the words around the number, and up to three of the longer values",
      [t["full"] for t in _a["ties"]] == [[0.72481, 0.72482, 0.72483]] and "| ..." in aa.report(_a).split("ends in a 5 (", 1)[-1]
      and "Aqui vem 0,73 no fim" in aa.report(_a).split("ends in a 5 (", 1)[-1].split("\n\n", 1)[0], _a["ties"])
_a = aa.audit(one("Dá 0,13, 0,23, 0,33, 0,43, 0,53 e 0,63.", "0.125\n0.225\n0.325\n0.425\n0.525\n0.625"))
check("v2.12.33 ... every one of them is in the result (six here)", len(_a["ties"]) == 6 and "ends in a 5 (6): " in aa.report(_a), _a["ties"])
for what, printed, other in (("a share", "0.7375\n0.7374919\n0.7376", "0.7376"), ("a percentage", "0.7375\n0.7374919\n73.76", "73.76")):
    _r = aa.report(aa.audit(one("Vai até 73,8%.", printed)))
    check(f"v2.12.33 ... a wrong one names the printed value that rounds to the answer, {what} too: the reader decides",
          f"73,8%  from 0.7375: the last digit looks wrong, unless the number comes from {other}, which rounds to it "
          "(also printed: 0.7374919)" in _r, _r[-900:])
_a = aa.audit(one("Dá 0,73.", "0.725\n0.7252\n0.7312"))
check("v2.12.33 ... and only a wrong one does", [(t["side"], t["other"]) for t in _a["ties"]] == [("right", [])]
      and "unless" not in aa.report(_a).split("ends in a 5 (", 1)[-1].split("\n\n", 1)[0], _a["ties"])
_r = aa.report(aa.audit(one("Dá 0,73.", "0.725\n0.72482\n0.72513")))
check("v2.12.33 ... and says when the longer values are on both sides",
      "from 0.725: the printed values near it are on both sides (also printed: 0.72482, 0.72513)" in _r, _r[-900:])

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if sum(ok) == len(ok) else 1)
