"""Audit the final answer of a Claude Code session against what its scripts printed, without a model.

Whoever evaluates a validation session reads the answer and checks two things by hand: that every number in it was
printed by a script that ran (section 4 of SKILL.md: numbers come from code), and that the WARNING and NOTICE lines
the skill printed reached the answer. Both kinds of finding kept coming back (the scoreboard of answer findings in the
development notes, December 2026: numbers worked out by hand in five validations, warnings not passed on in four).
This tool reads the transcript and prints a checklist for that reading. It does not judge the interpretation and does
not decide whether a validation passed.

What it reports:
  1. every number of the final answer (the assistant's text after its last tool call), in one class:
       printed       the same value, with 3 or more significant digits, in the output of a Bash or PowerShell call;
       rounded       the rounding of a printed value, with 4 or more significant digits;
       input         in the request, in a command or in code the session wrote;
       weak match    the same value or a rounding of a printed one, but with too few digits to tell where it came
                     from. In 32 validation transcripts (v2.6.10 to v2.12.10), numbers of the answers moved by 7% to
                     25% and shown with the same digits still equalled some printed value in 59%, 33%, 10% and 1% of
                     cases with 1, 2, 3 and 4 significant digits, and still were the rounding of one in 88%, 56%, 15%
                     and 2%. A number worked out by hand usually has 2 digits and lands here;
       read          only in a file or a search result the session read;
       constant      a fixed quantile (1.96, 1.645, 2.576, 1.282, 0.6745);
       year          a whole number from 1900 to 2100;
       no source     none of the above: read these first.
     Whole numbers below 10 are not classed (counts, lags, list items). A number followed by "pp" or "p.p." is a
     percentage.
  2. sentences with a sign of arithmetic done in the text: "≈", "~=" or "=" with an operator, a power in superscript
     or a square root in the 30 characters before it ("0,99⁴⁰⁰ ≈ 1,8%", "1 − 3/12 = 75%"; not "p ≈ 9×10⁻¹²"), and
     "N vez(es)" / "N times" with a decimal N ("1,74 vez"), unless the number they give is printed, or is in a file
     the session read, as it is with 3 or more significant digits. Each says whether a printed value rounds to it;
  3. the WARNING, NOTICE and CAUTION lines and the library warnings ("...Warning:") the scripts printed, once per
     wording (digits replaced by #), each with its "action:" line, and whether one of its numbers with 3 or more
     significant digits appears in the answer (a shorter one matches by chance: "60%" of a warning met another 60%).
     Answers are often in another language than the warnings, so a missing number is a hint to read, not a finding.

Not caught (measured on the same transcripts): a unit conversion with a whole result ("157 trading days, about 7
months"), a note printed without a WARNING or NOTICE label, a difference or ratio of two numbers of the same sentence
written without a marker (the search for such pairs flagged intervals and table rows far more often than real ones).

Usage (from the repository root):
    python tools/answer_audit.py <transcript.jsonl> [more transcripts] [--json] [--all-text]
The transcript is either the session file Claude Code keeps (~/.claude/projects/<folder>/<id>.jsonl) or the
stream-json of `claude -p --output-format stream-json`, in UTF-8 or UTF-16. Exit code 0 when every file was read,
2 when one could not be read. Not part of the packaged skill: someone who installs the skill never runs this.
"""
from __future__ import annotations

import argparse
import bisect
import importlib.util
import json
import re
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("usage_evals", Path(__file__).resolve().parent / "usage_evals.py")
_ue = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ue)
events = _ue.events                    # one reader of the transcript formats, shared with usage_evals

SHELLS = ("Bash", "PowerShell")
CONSTANTS = (1.96, 1.645, 2.576, 1.282, 0.6745)
# chance matches measured on 32 transcripts (see the docstring): significant digits -> share of numbers moved by 7%
# to 25% that still equal (EXACT) or round to (ROUND) some printed value
EXACT_CHANCE = {1: "59%", 2: "33%"}
ROUND_CHANCE = {1: "88%", 2: "56%", 3: "15%"}
_PP = re.compile(r"\s?(?:pp\b|p\.p\.|pontos percentuais|percentage points)")
SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_SUPMAP = str.maketrans(SUP + "⁻⁺", "0123456789-+")

# A number as written in an answer or an output: sign; digits with "." or "," (decimal or thousands) or groups of three
# separated by a space; an exponent (e-07, × 10⁻⁶, ×10^-6); a percent sign; a trailing x (a ratio). It does not start
# inside a word, a version (2.12.10), a date (02/01/2018) or a time (11:41), and does not end before a letter or digit.
NUM = re.compile(
    r"(?<![\w.,/\d])(?<!\d:)(?P<sign>[-−+]?)"
    r"(?P<mant>\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?(?![.,]?\d)|\d+(?:[.,]\d+)*)"
    r"(?P<exp>\s?[eE][-+−]?\d+|\s?[×x·]\s?10(?:\^[-−+]?\d+|[⁻⁺]?[" + SUP + r"]+))?"
    r"(?P<pct>\s?%)?(?P<times>[x×](?![\w]))?"
    r"(?![A-Za-zÀ-ÿ\d_/]|[.,]\d|:\d)")


def _readings(mant: str) -> list[tuple[str, int]]:
    """The possible readings of the digits of one number: (plain decimal string, decimals shown)."""
    m = mant.replace(" ", " ").replace(" ", " ")
    if " " in m:                                           # 1 475 or 759 242,5: thousands with spaces
        ip, _, fp = m.replace(" ", "").partition(",") if "," in m else m.replace(" ", "").partition(".")
        return [(ip + ("." + fp if fp else ""), len(fp))]
    seps = re.findall(r"[.,]", m)
    if not seps:
        return [(m, 0)]
    if len(seps) == 1:
        a, b = re.split(r"[.,]", m)
        out = [(a + "." + b, len(b))]                      # decimal separator
        if len(b) == 3 and a.lstrip("-") not in ("", "0"):  # or thousands (1.475 or 1,475): both kept
            out.append((a + b, 0))
        return out
    groups = re.split(r"[.,]", m)
    if len(set(seps)) == 2 and seps[-1] != seps[0] and all(len(g) == 3 for g in groups[1:-1]):
        ip = "".join(groups[:-1])                          # 1.234,56 or 1,234.56
        return [(ip + "." + groups[-1], len(groups[-1]))]
    if len(set(seps)) == 1 and all(len(g) == 3 for g in groups[1:]):
        return [("".join(groups), 0)]                      # 1.234.567
    return []                                              # a version or a date: not a number


def parse_number(m: re.Match) -> dict | None:
    """A NUM match as a number: its readings (value, half unit of the last digit shown), significant digits, %."""
    mant, exp = m.group("mant"), m.group("exp")
    reads = _readings(mant)[:1] if exp else _readings(mant)   # 1,317 × 10⁻⁶ is never a thousands separator
    if not reads:
        return None
    e = 0
    if exp:
        x = exp.strip()
        if x[:1] in "eE":
            e = int(x[1:].replace("−", "-"))
        else:
            p = x.split("10", 1)[1]
            e = int(p.lstrip("^").replace("−", "-").translate(_SUPMAP))
    neg = m.group("sign") in ("-", "−")
    out = []
    for s, d in reads:
        v = float(s) * 10.0 ** e
        out.append((-v if neg else v, 0.5 * 10.0 ** (e - d)))
    digits = re.sub(r"\D", "", reads[0][0]).lstrip("0") or "0"
    pct = bool(m.group("pct")) or bool(_PP.match(m.string, m.end()))
    return {"text": m.group(0).strip(), "readings": out, "sig": len(digits), "pct": pct,
            "integer": all(h >= 0.5 for _, h in out), "start": m.start(), "end": m.end()}


def numbers(text: str) -> list[dict]:
    return [n for n in (parse_number(m) for m in NUM.finditer(text or "")) if n]


# ----------------------------------------------------------------------------------------------- transcript
def parts(path) -> dict:
    """The final answer, the printed outputs, the inputs and what was read, from one transcript."""
    seq, result_text = [], None
    for o in events(path):
        t = o.get("type")
        if t == "result":
            result_text = o.get("result")
            continue
        if o.get("isSidechain"):
            continue                                       # a subagent's own conversation
        content = (o.get("message") or {}).get("content")
        if isinstance(content, str):
            if t == "user":
                seq.append(("input", content))
            continue
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt == "tool_use":
                seq.append(("use", (b.get("id"), b.get("name"), b.get("input") or {})))
            elif bt == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                seq.append(("result", (b.get("tool_use_id"), "" if c is None else str(c))))
            elif bt == "text":
                seq.append(("text" if t == "assistant" else "input", b.get("text", "")))
    names = {p[0]: p[1] for k, p in seq if k == "use"}
    last = max((i for i, (k, _) in enumerate(seq) if k == "use"), default=-1)
    final_texts = [p for k, p in seq[last + 1:] if k == "text"]
    all_texts = [p for k, p in seq if k == "text"]
    inputs = [p for k, p in seq if k == "input"]
    for k, p in seq:
        if k == "use":
            inp = p[2]
            inputs += [str(inp[key]) for key in ("content", "new_string", "command", "code") if key in inp]
    return {"final": "\n\n".join(final_texts) or (result_text or ""), "all_text": "\n\n".join(all_texts),
            "printed": [p[1] for k, p in seq if k == "result" and names.get(p[0]) in SHELLS],
            "read": [p[1] for k, p in seq if k == "result" and names.get(p[0]) not in SHELLS],
            "inputs": inputs, "tool_calls": sum(k == "use" for k, _ in seq)}


# ----------------------------------------------------------------------------------------------- classes
class Pool:
    """The absolute values of every number in some texts, sorted, for range queries."""

    def __init__(self, texts, with_pct_scaling=True):
        vals = []
        for t in texts:
            for n in numbers(t):
                for v, _ in n["readings"]:
                    vals.append(abs(v))
                    if n["pct"] and with_pct_scaling:
                        vals.append(abs(v) / 100)       # 4,0% printed is also 0.04
        self.v = sorted(vals)

    def near(self, x: float, tol: float) -> bool:
        i = bisect.bisect_left(self.v, x - tol)
        return i < len(self.v) and self.v[i] <= x + tol


def _targets(n: dict):
    """(value, half unit) pairs a number of the answer can be compared with: as written, and a percent as a share."""
    for v, h in n["readings"]:
        yield abs(v), h
        if n["pct"]:
            yield abs(v) / 100, h / 100


def _exact(n, pool):
    return any(pool.near(v, 1e-9 * v) for v, _ in _targets(n))


def _rounded(n, pool):
    return any(pool.near(v, h * (1 + 1e-9)) for v, h in _targets(n))


def strong_print(n: dict, printed: Pool) -> str | None:
    """'printed' (the same value, 3 or more significant digits) or 'rounded' (4 or more), or None: with fewer digits
    a match says little, because numbers that short match some printed value by chance (EXACT_CHANCE, ROUND_CHANCE)."""
    if n["sig"] >= 3 and _exact(n, printed):
        return "printed"
    if n["sig"] >= 4 and _rounded(n, printed):
        return "rounded"
    return None


def classify(n: dict, printed: Pool, inputs: Pool, read: Pool) -> str:
    strong = strong_print(n, printed)
    if strong:
        return strong
    if _exact(n, inputs):
        return "input"
    if _rounded(n, printed):
        return "weak match"
    if _rounded(n, inputs):
        return "input"
    if _rounded(n, read):
        return "read"
    if any(abs(abs(v) - c) < 1e-12 for v, _ in n["readings"] for c in CONSTANTS):
        return "constant"
    if n["integer"] and not n["pct"] and all(1900 <= v <= 2100 for v, _ in n["readings"]):
        return "year"
    return "no source"


ORDER = ["no source", "weak match", "read", "input", "constant", "year", "rounded", "printed"]

# ----------------------------------------------------------------------------------------------- signs of arithmetic
_SENT = re.compile(r"(?<=[.;!?])\s+(?=[A-ZÀ-Ý*(\"'“-])|\n+")
_APPROX = re.compile(r"≈|~=|(?<![<>!=])=(?!=)")
_OPERATOR = re.compile(r"[\d)][" + SUP + r"]+|√|[\d)]\s*[×/^]\s*[\d(√]")
_SCI = re.compile(r"\d\s?[×x·]\s?10(?:\^|[⁻⁺" + SUP + r"])")
_TIMES = re.compile(r"(?<![\w.,])(\d+[.,]\d+)\s*(?:vez(?:es)?|times)\b")


def arithmetic_signs(final: str, printed: Pool, read: Pool | None = None) -> list[dict]:
    """Sentences that show arithmetic done in the text and give a number that no script printed, and no file the
    session read holds, as it is (3 or more significant digits)."""
    read = read or Pool([])

    def given_as_is(n):
        return strong_print(n, printed) == "printed" or (n["sig"] >= 3 and _exact(n, read))

    out = []
    for sent in _SENT.split(final):
        s = sent.strip()
        if not s:
            continue
        for a in _APPROX.finditer(s):
            before, after = s[:a.start()], s[a.end():]
            ops = _OPERATOR.findall(_SCI.sub("", before[-30:]))
            given = numbers(after[:40])[:1]
            if ops and given and not given_as_is(given[0]):
                out.append({"kind": "operator before " + a.group(0), "number": given[0]["text"],
                            "rounds_a_printed_value": _rounded(given[0], printed), "sentence": s[:300]})
        for m in _TIMES.finditer(s):
            n = numbers(m.group(1))
            if n and not given_as_is(n[0]):
                out.append({"kind": "times", "number": n[0]["text"], "rounds_a_printed_value": _rounded(n[0], printed),
                            "sentence": s[:300]})
    return out


# ----------------------------------------------------------------------------------------------- warnings
_WARN = re.compile(r"^[ \t]*(?:[^\n]*?\.py:\d+: )?((?:WARNING|NOTICE|CAUTION)\b[^\n]*|(?:[A-Z]\w*)?Warning:[^\n]*)$", re.M)
_ACTION = re.compile(r"\n[ \t]*(action:[^\n]*)")      # matched at the end of the warning (no \A: it ignores pos)


def warnings_in(printed_texts: list[str], final: str) -> list[dict]:
    """Each distinct warning (digits replaced by #), how many times it was printed, and whether one of its numbers
    with 3 or more significant digits appears in the answer with the same value (shorter ones match by chance)."""
    ans = Pool([final], with_pct_scaling=False)
    seen = {}
    for t in printed_texts:
        for m in _WARN.finditer(t):
            line = m.group(1).strip()
            act = _ACTION.match(t, m.end())
            full = line + ("\n" + act.group(1).strip() if act else "")
            key = re.sub(r"\d+(?:[.,]\d+)*(?:e[-+]?\d+)?", "#", full)
            w = seen.setdefault(key, {"text": full[:400], "times": 0, "numbers_in_answer": []})
            w["times"] += 1
            for n in numbers(full):
                if n["sig"] >= 3:
                    if any(ans.near(abs(v), 1e-9 * abs(v)) for v, _ in n["readings"]):
                        if n["text"] not in w["numbers_in_answer"]:
                            w["numbers_in_answer"].append(n["text"])
    return list(seen.values())


# ----------------------------------------------------------------------------------------------- audit
def audit(path, all_text: bool = False) -> dict:
    p = parts(path)
    final = p["all_text"] if all_text else p["final"]
    printed, inputs, read = Pool(p["printed"]), Pool(p["inputs"]), Pool(p["read"])
    rows = []
    for n in numbers(final):
        if n["integer"] and not n["pct"] and all(abs(v) < 10 for v, _ in n["readings"]):
            continue
        cls = classify(n, printed, inputs, read)
        row = {"number": n["text"], "class": cls, "sig": n["sig"],
               "context": final[max(0, n["start"] - 70):n["end"] + 40].replace("\n", " ")}
        if cls == "weak match":
            ex = _exact(n, printed)
            row["how"] = "same value" if ex else "rounding"
            row["chance"] = (EXACT_CHANCE if ex else ROUND_CHANCE).get(n["sig"], "")
        rows.append(row)
    counts = {c: sum(r["class"] == c for r in rows) for c in ORDER}
    return {"file": str(path), "answer_chars": len(final), "tool_calls": p["tool_calls"],
            "outputs": len(p["printed"]), "counts": counts, "numbers": rows,
            "arithmetic": arithmetic_signs(final, printed, read), "warnings": warnings_in(p["printed"], final)}


def report(a: dict) -> str:
    L = [f"== {a['file']}",
         f"answer: {a['answer_chars']} characters; {a['tool_calls']} tool calls, {a['outputs']} Bash/PowerShell outputs",
         "This is a checklist for reading the answer; it does not judge the interpretation.",
         "numbers: " + ", ".join(f"{c} {a['counts'][c]}" for c in ORDER)]
    if not a["answer_chars"]:
        L.append("no final answer found (the session may have ended on a tool call)")
    ns = [r for r in a["numbers"] if r["class"] == "no source"]
    L.append(f"\n-- numbers with no source ({len(ns)}): read these first")
    L += [f"  {r['number']:>12}  | ...{r['context']}..." for r in ns]
    L.append(f"\n-- signs of arithmetic in the text ({len(a['arithmetic'])})")
    L += [f"  [{s['kind']}; " + ("rounds some printed value" if s["rounds_a_printed_value"] else "no printed value rounds to it")
          + f"] {s['number']}  | {s['sentence']}" for s in a["arithmetic"]]
    wk = [r for r in a["numbers"] if r["class"] == "weak match"]
    L.append(f"\n-- weak matches ({len(wk)}): the same value as, or a rounding of, some printed value, which numbers "
             "with this few digits also match by chance; check the ones that carry the conclusion")
    L += [f"  {r['number']:>12}  ({r['how']}, {r['sig']} digits, chance {r['chance']})" for r in wk]
    L.append(f"\n-- warnings printed ({len(a['warnings'])} distinct); a number of the warning in the answer is a hint "
             "that it was passed on, its absence a reason to look")
    for w in a["warnings"]:
        hint = ("numbers in the answer: " + ", ".join(w["numbers_in_answer"])) if w["numbers_in_answer"] \
            else "none of its numbers in the answer"
        L.append(f"  x{w['times']} [{hint}] " + w["text"].replace("\n", " | "))
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("transcripts", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true", help="one JSON object per transcript, as a list")
    ap.add_argument("--all-text", action="store_true", help="audit every text of the assistant, not only the final one")
    a = ap.parse_args(argv)
    out, code = [], 0
    for t in a.transcripts:
        try:
            out.append(audit(t, a.all_text))
        except OSError as e:
            print(f"cannot read {t}: {e}", file=sys.stderr)
            code = 2
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print("\n\n".join(report(x) for x in out))
    return code


if __name__ == "__main__":
    sys.exit(main())
