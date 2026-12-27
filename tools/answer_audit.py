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
       input         in the request, a command or code the session wrote, or text injected into the session (the
                     skill's own text); with 1 or 2 significant digits, only when no printed value matches it either;
       weak match    the same value or a rounding of a printed one, but with too few digits to tell where it came
                     from. In 32 validation transcripts (v2.6.10 to v2.12.10), the numbers of the answers with their
                     significant digits replaced at random, in the same form (same magnitude, decimals shown and
                     trailing zeros: 1,00 -> 4,00, 0,285 -> 0,614), still equalled some printed value in 60%, 28%, 3%
                     and 0% of cases with 1, 2, 3 and 4 significant digits, and still were the rounding of one in
                     73%, 49%, 6% and 1% (another seed: within 1 point). These are averages over the forms of each
                     length: a round whole number matches less often (32% with 1 digit). A number worked out by hand
                     usually has 2 digits and lands here;
       read          only in a file or a search result the session read;
       constant      a fixed quantile (1.96, 1.645, 2.576, 1.282, 0.6745);
       year          a whole number from 1900 to 2100;
       threshold     a conventional level right after <, >, ≤ or ≥ (0.1, 0.05, 0.01, 0.005, 0.001 and smaller
                     powers of ten; also as percentages): "p < 0,001" for a printed p-value of 3e-07 (v2.12.25).
                     The sign is not read for what it compares: "em > 10% dos casos" or "erro < 1%" is a
                     threshold too, so the report lists them; "=> 0,05", "-> 0,01", ">> 0,01", a Markdown quote
                     and the ">" that closes an HTML tag ("nível<br>0,05") are not;
       no source     none of the above: read these first.
     Significant digits do not count trailing zeros (1,00 and 100% have 1, 2.400 has 2): a round number is no rarer
     than its short form. Whole numbers below 10 without a percent sign are not classed (counts, lags, list items).
     Since v2.12.25: a whole number of 2 or more significant digits that ends in zeros is a rounding at its last
     digit that is not zero (32.300 is the rounding of a printed 32,269; 51.000 of 50,982; 100 and 2.000, with one
     significant digit, and every percentage with the sign, 120% and 1.200% included, are compared as written;
     "120 por cento" in words is read as the whole number 120); "mil", "milhão/milhões", "bilhão/bilhões", "thousand", "million"
     and "billion" after a number give it a second reading (32,3 mil is 32.3, for a script that prints in
     thousands, and 32300 to the nearest hundred); a unit after a slash does not hide the number before it
     (R$ 32,269/mês; 3/12 and 50/50 are still not numbers); and in the printed outputs two numbers a single space
     apart whose second starts with three digits ("90 164.13", a row of a table) count as the two numbers and as
     the one a thousands separator would make. Measured on 35 validation transcripts (v2.7.1 to v2.12.21) with the
     replacement of digits described above, two seeds: a whole number ending in zeros was by chance the rounding
     of a printed value in 19% of cases with 2 significant digits and 7% to 9% with 3 (10% to 12% and 0% when
     compared as written, as before); over all numbers the rates moved by at most 1 point.
     A number followed by "pp", "p.p." or "pontos percentuais" is a percentage. Model orders (GARCH(1,1)) and ISO
     dates are not numbers; IC(0,21, 0,43) and exp(8,46) are. Documents the session wrote (.md, .txt, .html, .rst,
     .tex, by Write or Edit, or as literal text by cat <<, echo, tee or Set-Content) are not a source: a sum worked
     out by hand and copied into a summary is still worked out by hand. A command that runs a program (python, py,
     Rscript, node) is code, an input, even when it sends its output to a .txt.
  2. sentences with a sign of arithmetic done in the text: "≈", "~=" or "=" with an operator (×, /, ^), a power in
     superscript or a square root in the 30 characters before it ("0,99⁴⁰⁰ ≈ 1,8%", "1 − 3/12 = 75%"; not
     "p ≈ 9×10⁻¹²"; since v2.12.25 a currency sign or bold marks between the operator and the number do not hide
     it: "2.000 × R$ 16,13 ≈ **R$ 32.300**"), "N vez(es)" / "N times" with a decimal N ("1,74 vez"; not a count
     of thousands, "2.000 vezes", "4.999 vezes os dados" or "10,000 times", unless what it is compared with
     follows: "2.000 vezes maior", "2.500 vezes acima do limite", "1.475 vezes o do ano anterior", "1,200 times
     the baseline", "2,000 times faster", "2.000 vezes esse valor". Not seen as a ratio: an article and a noun
     ("1.500 vezes o desvio-padrão"), and "the ratio is 1.475 times" at the end of a sentence; the number is
     still in the list), and
     "N,Nx maior/menor/mais/menos"; unless
     the number they give is printed (the same value or a rounding, 3 or more significant digits) or is in a file the
     session read as it is. Each says whether a printed value rounds to it. A sum, a difference or a function
     ("100 + 150 = 250", "exp(8,46) ≈ 4.700") is not a sign: its number shows up as "no source" when nothing printed it;
  3. (v2.12.33) the numbers of the answer that lie exactly halfway from a printed number, each once: "0,73" when the
     script printed 0.725, "75,7%" for 0.7575. The printed number ends in a 5, so it does not tell whether the answer
     has the right last digit (0.72482 prints as 0.725 and is 0,72): seven validation answers of v2.12.24 to v2.12.31 had
     it wrong. When another printed value agrees with the printed number and has more digits, the line says on which
     side it is; that value may be another quantity, so it is a hint. A number with no source is also tried as a
     percentage without its sign. When the longer value says "wrong" and another printed value rounds to the number of
     the answer, the line gives that value too: the number may come from it. Not listed: a number that is also printed
     as the answer writes it, a whole printed number with no longer value next to it (a count, a year), and a last digit
     lost in another way (0.7349 quoted as 0,74);
  4. the WARNING, NOTICE and CAUTION labels (followed by ":" or "]", anywhere on a line after a character that is not
     part of a word: "[WARNING] x", "(WARNING: x)", a printed list of warnings, a grep -n line) and the library
     warnings ("...Warning:", also after <stdin>:3: or sys:1:) the scripts printed, once per wording (numbers replaced
     by #), each with its "action:" line, and whether one of its numbers with 3 or more significant digits appears in
     the answer (a shorter one matches by chance: "60%" of a warning met another 60%). Also the findings printed as
     dicts ({'level': 'warning', 'message': ..., 'action': ...}), and the warnings of a script's output saved to a
     file and read back (the large outputs Claude Code saves in tool-results/, or a file a command redirected to).
     One per line, from its first label. Not counted: a printed line of code that would print a warning (print(,
     warnings.warn(, an assignment of a string, a format string) and a label with nothing after it ("WARNING: none",
     a table cell). Not seen either (v2.12.27): the line reporting prints for a call with show=False
     ("run_manifest (show=False): 1 finding(s): file_missing"), also when it marks a finding that is not printed in
     full under it ("(WARNING, not in full)", "(WARNING, same text in full earlier in this process)"): a finding that
     is on the screen only as such a mark is not in this list, so read the lines with "(show=False):" by hand.
     The functions of the other modules (v2.12.28) print their warnings with show=False as labelled lines, which are
     read; after five texts of one kind they print one line without a label ("inference.describe_dist (show=False):
     5 texts of this kind of warning were printed in full; ...") and the later warnings of that kind are only in the
     returned object, so that line is read by hand too.
     Answers are often in another language than the warnings, so a missing number is a hint to read, not a finding;
  5. notes when the audit may have looked at the wrong text: a text before the last tool call longer than the final
     answer, a final answer with no number, two or more requests typed in the session (the skill's injected text,
     task notifications, interruptions, a compaction summary and ! commands are not requests; the arguments of a
     /command are), no event read.

Not caught (measured on the same transcripts): a unit conversion with a whole result ("157 trading days, about 7
months"), a note printed without a WARNING or NOTICE label, a difference or ratio of two numbers of the same sentence
written without a marker (the search for such pairs flagged intervals and table rows far more often than real ones).

Usage (from the repository root):
    python tools/answer_audit.py <transcript.jsonl> [more transcripts] [--json] [--all-text] [--out FILE]
Output (v2.12.12): --out FILE writes the report in UTF-8 itself and prints nothing; use it on Windows, where a
redirected stdout is cp1252 (a pipe such as PowerShell's `| Out-File` also re-encodes through the console code page).
Printed to the console, a file or a pipe, the report never stops on a character the stream cannot encode (the
skill's _console module): through a pipe a sign such as "−" may come out as "?" in the text report. --json escapes
every non-ASCII character (\u2212), so the JSON is the same, byte for byte, through any channel and platform.
The transcript is either the session file Claude Code keeps (~/.claude/projects/<folder>/<id>.jsonl) or the
stream-json of `claude -p --output-format stream-json`, in UTF-8 or UTF-16. Exit code 0 when every file was read and
the report written; 2 when a transcript could not be read or held no event (the others are still reported), or when
--out could not be written (nothing is left at that path). Not part of the packaged skill: someone who installs the
skill never runs this.
"""
from __future__ import annotations

import argparse
import bisect
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

# v2.12.12: a redirected stdout on Windows is cp1252 and raised on the "−" of the answers (validation of v2.12.11 on
# notebook 1). Importing usage_evals runs its tolerant_output(): the skill's _console makes stdout and stderr tolerant
# (a regular file becomes UTF-8), or errors="replace" in a copy of tools/ without it. Nothing is printed before.
_spec = importlib.util.spec_from_file_location("usage_evals", Path(__file__).resolve().parent / "usage_evals.py")
_ue = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ue)
events = _ue.events                    # one reader of the transcript formats, shared with usage_evals

SHELLS = ("Bash", "PowerShell")
CONSTANTS = (1.96, 1.645, 2.576, 1.282, 0.6745)
# chance matches measured on 32 transcripts (see the docstring): significant digits (trailing zeros not counted) ->
# share of numbers with their significant digits replaced at random, in the same form, that still equal (EXACT) or
# round to (ROUND) some printed value
EXACT_CHANCE = {1: "60%", 2: "28%"}
ROUND_CHANCE = {1: "73%", 2: "49%", 3: "6%"}
SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_SUPMAP = str.maketrans(SUP + "⁻⁺", "0123456789-+")
_SPACES = "\u00a0\u202f\u2009 "
_PP = re.compile(r"\s?(?:pontos percentuais|percentage points)\b")
# v2.12.25: a word after the number that scales it (R$ 32,3 mil); milh... before mil
_SCALE = re.compile(r"\s?(?:(milh(?:ão|ões)|million)|(bilh(?:ão|ões)|billion)|(mil|thousand))(?![\wÀ-ÿ])", re.I)
_DOC = r"\.(?:md|txt|html?|rst|tex)\b"                    # documents the agent writes: not a source of numbers
_WRITES_TO = r"(?:>>?|\btee(?:\s+-a)?|\b(?:Out-File|Set-Content|Add-Content)\b[^|;&\n]*?)\s*['\"]?"
_DOC_REDIRECT = re.compile(_WRITES_TO + r"[^\s'\"|;&>]*" + _DOC, re.I)
# a command that runs a program keeps its code as an input, whatever it does with the output (review r2, S2-2)
_INTERPRETER = re.compile(r"(?:^|[\s;&|(\"'])(?:[^\s\"']*[\\/])?(?:python[0-9.]*|py|Rscript|node|julia)(?:\.exe)?(?=[\s\"']|$)")
_REDIRECT_TARGET = re.compile(_WRITES_TO + r"([^\s'\"|;&>]+\.\w+)", re.I)
_INJECTED = ("Base directory for this skill", "<task-notification", "<command-", "<local-command", "<system-reminder",
             "Caveat:", "[Request interrupted", "<bash-")
_COMMAND_ARGS = re.compile(r"<command-args>(.*?)</command-args>", re.S)

# A number as written in an answer or an output: sign; digits with "." or "," (decimal or thousands) or groups of three
# separated by a space (also a no-break or thin space); an exponent (e-07, × 10⁻⁶, ×10^-6); a percent sign or pp; a
# trailing x (a ratio). It does not start inside a word, a version (2.12.10), a date (02/01/2018) or a time (11:41), and
# does not end before a letter or digit; a unit after a slash is not part of it (R$ 32,269/mês; v2.12.25), a digit after
# a slash is (3/12, 50/50: not numbers). Model orders (GARCH(1,1)) and ISO dates (2026-12-14) are masked first.
NUM = re.compile(
    r"(?<![\w.,/\d])(?<!\d:)(?P<sign>[-−+]?)"
    r"(?P<mant>\d{1,3}(?:[" + _SPACES + r"]\d{3})+(?:[.,]\d+)?(?![.,]?\d)|\d+(?:[.,]\d+)*)"
    r"(?P<exp>\s?[eE][-+−]?\d+|\s?[×x·]\s?10(?:\^[-−+]?\d+|[⁻⁺]?[" + SUP + r"]+))?"
    r"(?P<pct>\s?%)?(?P<pp>\s?(?:pp|p\.p\.)(?![\w]))?(?P<times>[x×](?![\w]))?"
    r"(?![A-Za-zÀ-ÿ\d_]|/\s?\d|[.,]\d|:\d)")
_MASK = re.compile(r"[A-Za-z]\(\d+(?:\s?,\s?\d+)+\)|\b\d{4}-\d{2}-\d{2}\b")
_DECIMAL_COMMA = re.compile(r"\d,\d{2}")                   # IC(0,21, 0,43) and exp(8,46) are numbers, not an order


def _readings(mant: str) -> list[tuple[str, int]]:
    """The possible readings of the digits of one number: (plain decimal string, decimals shown)."""
    m = re.sub("[" + _SPACES + "]", " ", mant)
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


def _sig(plain: str) -> int:
    """Significant digits of a plain decimal string, without leading or trailing zeros: 1,00 has 1, 2.400 has 2,
    0,0025 has 2 (a round number is no rarer than its short form, so it is no stronger evidence)."""
    return max(1, len(re.sub(r"\D", "", plain).strip("0")))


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
    if abs(e) > 300:
        return None                                        # 1×10^400: not a double
    neg = m.group("sign") in ("-", "−")
    pct = bool(m.group("pct") or m.group("pp")) or bool(_PP.match(m.string, m.end()))
    sc = None if (exp or pct) else _SCALE.match(m.string, m.end())
    factor = (1e6 if sc.group(1) else 1e9 if sc.group(2) else 1e3) if sc else 1.0
    out = []
    for s, d in reads:
        v = float(s) * 10.0 ** e
        half = 0.5 * 10.0 ** (e - d)
        zeros = len(s) - len(s.rstrip("0")) if d == 0 and not exp and not pct else 0   # 120% is compared as written
        if zeros and _sig(s) >= ZEROS_FROM:    # 32300: a rounding at the hundreds; 100 and 2000 are compared as written
            half = 0.5 * 10.0 ** zeros
        out.append((-v if neg else v, half))
        if sc:                                 # R$ 32,3 mil: 32300 to the hundred, or 32.3 printed in thousands
            out.append(((-v if neg else v) * factor, half * factor))
    return {"text": m.group(0).strip(), "readings": out, "sig": min(_sig(s) for s, _ in reads), "pct": pct,
            "integer": all(h >= 0.5 for _, h in out), "start": m.start(), "end": m.end(),
            "pieces": _pieces(m) if not sc else []}


def _pieces(m: re.Match) -> list[str]:
    """The parts of a number written with single plain spaces as thousands separators ("90 164.13" -> "90",
    "164.13"): in a printed table they are more often two numbers than one (v2.12.25). A no-break or thin space
    is a separator someone chose: not split."""
    mant = m.group("mant")
    if " " not in mant or re.search("[\u00a0\u202f\u2009]", mant):
        return []
    parts = mant.split(" ")
    tail = m.group(0)[m.group(0).index(mant) + len(mant):] if not m.group("times") else ""
    return parts[:-1] + [parts[-1] + tail]


def numbers(text: str) -> list[dict]:
    text = text or ""
    masked = [(a.start(), a.end()) for a in _MASK.finditer(text) if not _DECIMAL_COMMA.search(a.group(0))]
    out = []
    for m in NUM.finditer(text):
        if any(a <= m.start() < b for a, b in masked):
            continue
        n = parse_number(m)
        if n:
            out.append(n)
    return out


# ----------------------------------------------------------------------------------------------- transcript
def _text(x) -> str:
    return x if isinstance(x, str) else ""


def _basename(path: str) -> str:
    """The file name of a Windows or POSIX path, in lower case (Path(...).name does not split on \\ on Linux)."""
    return re.split(r"[\\/]", path.strip("'\""))[-1].lower()


def parts(path) -> dict:
    """The final answer, the printed outputs, the inputs, what was read and the documents the agent wrote."""
    seq, result_text, n_events = [], None, 0
    for o in events(path):
        n_events += 1
        if not isinstance(o, dict):
            continue
        t = _text(o.get("type"))
        meta = bool(o.get("isMeta") or o.get("isCompactSummary"))
        if t == "result":
            result_text = _text(o.get("result"))
            continue
        if o.get("isSidechain"):
            continue                                       # a subagent's own conversation
        msg = o.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            if t == "user":
                seq.append(("context" if meta else "input", content))
            continue
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt == "tool_use":
                inp = b.get("input")
                seq.append(("use", (_text(b.get("id")), _text(b.get("name")), inp if isinstance(inp, dict) else {})))
            elif bt == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(_text(x.get("text")) for x in c if isinstance(x, dict) and x.get("type") == "text")
                seq.append(("result", (_text(b.get("tool_use_id")), _text(c))))
            elif bt == "text":                         # other event types (attachments) are context, not requests
                kind = {"assistant": "text", "user": "context" if meta else "input"}.get(t, "context")
                seq.append((kind, _text(b.get("text"))))
    names = {p[0]: p[1] for k, p in seq if k == "use"}
    last = max((i for i, (k, _) in enumerate(seq) if k == "use"), default=-1)
    final_texts = [p for k, p in seq[last + 1:] if k == "text"]
    before = [p for k, p in seq[:last + 1] if k == "text"]
    requests = []
    for k, p in seq:
        if k != "input" or not p.strip():
            continue
        if p.lstrip().startswith(_INJECTED):
            args = _COMMAND_ARGS.search(p)            # /command with arguments: the arguments are the request
            if args and args.group(1).strip():
                requests.append(args.group(1))
            continue
        requests.append(p)
    inputs = [p for k, p in seq if k in ("input", "context")]
    documents, redirected = [], set()
    for k, p in seq:
        if k != "use":
            continue
        name, inp = p[1], p[2]
        if name in ("Write", "Edit", "MultiEdit") and re.search(_DOC + r"$", str(inp.get("file_path", "")), re.I):
            documents += [str(inp[key]) for key in ("content", "new_string") if key in inp]
            continue
        for key in ("content", "new_string", "command", "code"):
            if key not in inp:
                continue
            text = str(inp[key])
            if key == "command":
                redirected |= {_basename(x) for x in _REDIRECT_TARGET.findall(text)}
                if _DOC_REDIRECT.search(text) and not _INTERPRETER.search(text):
                    documents.append(text)             # literal text written to a .md or .txt (cat <<, echo, tee)
                    continue
            inputs.append(text)
    # a script's output saved to a file and read back (the large outputs Claude Code saves in tool-results/, or a
    # file a command of the session redirected to): its warnings are listed (review r2, S2-1); its numbers stay "read"
    paths = {p[0]: str(p[2].get("file_path", "")) for k, p in seq if k == "use" and p[1] == "Read"}
    read_outputs = [p[1] for k, p in seq if k == "result" and p[0] in paths
                    and ("tool-results" in paths[p[0]].replace("\\", "/") or _basename(paths[p[0]]) in redirected)]
    return {"final": "\n\n".join(final_texts) or (result_text or ""), "all_text": "\n\n".join(before + final_texts),
            "longest_text_before": max((len(x) for x in before), default=0), "requests": len(requests),
            "printed": [p[1] for k, p in seq if k == "result" and names.get(p[0]) in SHELLS],
            "read": [p[1] for k, p in seq if k == "result" and names.get(p[0]) not in SHELLS],
            "inputs": inputs, "documents": documents, "read_outputs": read_outputs,
            "tool_calls": sum(k == "use" for k, _ in seq), "events": n_events}


# ----------------------------------------------------------------------------------------------- classes
class Pool:
    """The absolute values of every number in some texts, sorted, for range queries."""

    def __init__(self, texts, with_pct_scaling=True):
        vals = []
        for t in texts:
            for n in numbers(t):
                for k in [n] + [x for piece in n["pieces"] for x in numbers(piece)]:
                    for v, _ in k["readings"]:
                        vals.append(abs(v))
                        if k["pct"] and with_pct_scaling:
                            vals.append(abs(v) / 100)       # 4,0% printed is also 0.04
        self.v = sorted(vals)

    def near(self, x: float, tol: float) -> bool:
        i = bisect.bisect_left(self.v, x - tol)
        return i < len(self.v) and self.v[i] <= x + tol

    def between(self, lo: float, hi: float) -> list[float]:
        return self.v[bisect.bisect_left(self.v, lo):bisect.bisect_right(self.v, hi)]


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


# ">" needs a character before it that is not part of an arrow, another sign or a line start: "=> 0,05", "-> 0,01",
# ">> 0,01" and a Markdown quote ("> 0,05 é o nível") are not comparisons (review r1 of v2.12.25). "<", "≤" and "≥"
# have no such readings, so they count at the start of a line too; "<<" is not a comparison with a level (r2)
_BOUND = re.compile(r"(?:(?<=[^\n\-=<>])>=?|(?<![<>])<=?|≤|≥)\s*(?:\*\*|__)?\s*$")
_TAG_END = re.compile(r"<[A-Za-z/][^<>\s]*>\s*$")     # the ">" that closes an HTML tag: "nível<br>0,05" (r2)
ZEROS_FROM = 2                     # significant digits from which final zeros of a whole number are a rounding
_LEVELS = tuple(10.0 ** -k for k in range(1, 13)) + (0.05, 0.005)


def is_threshold(n: dict, before: str) -> bool:
    """A conventional level right after a comparison sign: "p < 0,001", "(p > 0,05)", "p < 1%" (v2.12.25). before: the characters just before the number (audit gives 8)."""
    if not _BOUND.search(before) or _TAG_END.search(before):
        return False
    return any(abs(v - c) <= 1e-9 * c for v, _ in _targets(n) for c in _LEVELS)


def classify(n: dict, printed: Pool, inputs: Pool, read: Pool, before: str = "") -> str:
    strong = strong_print(n, printed)
    if strong:
        return strong
    if is_threshold(n, before):
        return "threshold"
    if n["sig"] >= 3 and _exact(n, inputs):
        return "input"
    if _rounded(n, printed):
        return "weak match"                    # before a short input: with 1 or 2 digits an input match is chance too
    if _rounded(n, inputs):
        return "input"
    if _rounded(n, read):
        return "read"
    if any(abs(abs(v) - c) < 1e-12 for v, _ in n["readings"] for c in CONSTANTS):
        return "constant"
    if n["integer"] and not n["pct"] and all(1900 <= v <= 2100 for v, _ in n["readings"]):
        return "year"
    return "no source"


ORDER = ["no source", "weak match", "read", "input", "threshold", "constant", "year", "rounded", "printed"]

# ----------------------------------------------------------------------------------------------- signs of arithmetic
_SENT = re.compile(r"(?<=[.;!?])\s+(?=[A-ZÀ-Ý*(\"'“-])|\n+")
_APPROX = re.compile(r"≈|~=|(?<![<>!=])=(?!=)")
_MARK = r"(?:\*\*|__)?"                                  # bold marks around a number (v2.12.25)
_OPERATOR = re.compile(r"[\d)][" + SUP + r"]+|√|[\d)]" + _MARK + r"\s*[×/^]\s*" + _MARK
                       + r"\s*(?:R\$|US\$|\$|€|£)?\s*[\d(√]")
_SCI = re.compile(r"\d\s?[×x·]\s?10(?:\^|[⁻⁺" + SUP + r"])")
_TIMES = re.compile(r"(?<![\w.,])(\d+[.,]\d+)(?:\s*(?P<count>vez(?:es)?|times)\b|\s?[x×]\s+(?:maior|menor|mais|menos|"
                    r"larger|smaller|higher|lower|bigger|greater)\b)")
# what a quantity is compared with, right after "vezes"/"times": then "2.000 vezes" is a ratio, not a count. A bare
# article and a noun ("2.000 vezes os blocos", "5.000 vezes o processo") is the usual way to describe a resampling
# and stays a count; an article and "do/da/de/que" ("1.475 vezes o do ano anterior") is a comparison (r1 and r2)
_COMPARES = re.compile(r"\s+(?:(?:o|a|as|tão)\s+)?(?:maior|menor|mais|menos|superior|inferior|acima|abaixo|pior|melhor|"
                       r"larger|smaller|higher|lower|bigger|greater|more|less|faster|slower|worse|better|as|above|"
                       r"below|the|what|that|this|these|those|its|their)\b"
                       r"|\s+(?:o|a|os|as)\s+(?:d[oae]s?|que)\b"
                       r"|\s+(?:ess[ea]s?|est[ea]s?|aquel[ea]s?|seus?|suas?)\b"
                       r"|\s+(?:e\s+mei[ao]|and\s+a\s+half)\b", re.I)


def tie(n: dict, printed: Pool, no_source: bool = False) -> dict | None:
    """The printed number halfway between the number of the answer and its neighbour, if there is one (0.725 for 0,73,
    0.7575 for 75,7%), and what the other printed values say of the side: "right", "wrong" or "not told" (v2.12.33).
    None for a number printed as the answer writes it, and for a whole printed number with no longer value next to it
    (130 and 125, 2030 and 2025: counts and years). The longer value is also looked for as a percentage or a share of the
    printed one (61.65 and 0.61646). other: with "wrong", a printed value that rounds to the number of the answer, which
    may be where it comes from (3,9 for 0.0387255, with a 0.0385 of something else) or may be a neighbour (73,8% for
    0.7374919, printed 0.7375, with 0.7376 of another method): the reader decides. no_source: the number is also read as
    a percentage written without its sign ("+4,7 a +8,7" for 0.0465 and 0.0865)."""
    if _exact(n, printed):
        return None
    pairs = list(_targets(n)) + ([(abs(v) / 100, h / 100) for v, h in n["readings"]] if no_source else [])
    for v, h in pairs:
        for p in (v - h, v + h):
            eps = 1e-9 * v
            if not printed.near(p, eps):
                continue
            full = [(q, q / s) for s in (1, 100, 0.01) for q in printed.between(s * (p - h / 10), s * (p + h / 10))
                    if abs(q / s - p) > eps]
            if not full and p >= 10 and abs(p - round(p)) <= eps:
                continue
            sides = {abs(x - v) < h for _, x in full}
            side = "not told" if len(sides) != 1 else "right" if sides.pop() else "wrong"
            other = [q for w, g in pairs for q in printed.between(w - g, w + g) if g - abs(q - w) > eps] if side == "wrong" else []
            return {"printed": float(f"{p:.12g}"), "full": [q for q, _ in full][:3], "other": other[:1], "side": side}
    return None


def arithmetic_signs(final: str, printed: Pool, read: Pool | None = None) -> list[dict]:
    """Sentences that show arithmetic done in the text and give a number that no script printed (the same value, or a
    rounding, with 3 or more significant digits) and no file the session read holds as it is."""
    read = read or Pool([])

    def given_as_is(n):
        return bool(strong_print(n, printed)) or (n["sig"] >= 3 and (_rounded(n, printed) or _exact(n, read)))

    out = []
    for sent in _SENT.split(final):
        s = sent.strip()
        if not s:
            continue
        for a in _APPROX.finditer(s):
            window = s[max(0, a.start() - 30):a.start()]
            ops = _OPERATOR.findall(_SCI.sub("", window))
            given = numbers(s[a.end():a.end() + 40])[:1]
            if ops and given and not given_as_is(given[0]):
                out.append({"kind": "operator before " + a.group(0), "number": given[0]["text"],
                            "rounds_a_printed_value": _rounded(given[0], printed), "sentence": s[:300]})
        for m in _TIMES.finditer(s):
            n = numbers(m.group(1))
            if n and m.group("count") and len(n[0]["readings"]) > 1 and not _COMPARES.match(s, m.end()):
                continue                               # "2.000 vezes", "4.999 vezes os dados": a count of repetitions
            if n and not given_as_is(n[0]):
                out.append({"kind": "times", "number": n[0]["text"], "rounds_a_printed_value": _rounded(n[0], printed),
                            "sentence": s[:300]})
    return out


# ----------------------------------------------------------------------------------------------- warnings
# A label anywhere on a line, after a character that is not part of a word, and followed by ":" or "]" (with an
# optional "(name)" between): "WARNING: x", "  NOTICE: x", "[WARNING] x", "125:  WARNING: x" (grep -n),
# "(WARNING: x)", "['WARNING: x', ...]" (a printed list). Library warnings: "...Warning:" after a path, <stdin>:3:,
# sys:1: or a space. A line of code that would print a warning (print(, warnings.warn(, raise, an assignment of a
# string, f"...) is not a warning: `cat script.py` or a grep of the skill's code would list every warning it can give.
_LABEL = re.compile(r"(?<![\w])(?:(?:WARNING|NOTICE|CAUTION)(?:\s*\([^)\n]{0,60}\))?\s*[:\]]|(?:[A-Z]\w*)?Warning:)")
_CODE = re.compile(r"\b(?:print|warn|warnings\.warn|_finding|append|format|logger\.\w+|raise\s+\w+)\s*\(|"
                   r"\b\w+\s*\+?=\s*[fr]?['\"]|\bf['\"]$|^\s*#")
_NOT_A_WARNING = re.compile(r"\s*(?:$|\||\*|none\b|nenhum\b|n/a\b|-+\s*$)", re.I)   # "WARNING: none", a table cell
# the findings of v2.7.0 on, printed as a dict: {'level': 'warning', 'message': '...', 'action': '...'}
_DICT_FINDING = re.compile(r"""['"]level['"]\s*:\s*['"](warning|notice|caution)['"]\s*,\s*['"]message['"]\s*:\s*"""
                           r"""(['"])((?:(?!\2)[^\\]|\\.)*)\2(?:\s*,\s*['"]action['"]\s*:\s*(['"])((?:(?!\4)[^\\]|\\.)*)\4)?""")
_ACTION = re.compile(r"\n[ \t]*(action:[^\n]*)")      # matched at the end of the warning's line (no \A: it ignores pos)
_KEY_NUM = re.compile(r"(?<![\w.])[-−+]?\d+(?:[.,]\d+)*(?:[eE][-+−]?\d+)?(?:ms|s|x)?(?![\w])")
_ORDER = re.compile(r"[A-Za-z]\(\d+(?:\s?,\s?\d+)*\)")


def _wording(text: str) -> str:
    """The text with its numbers replaced by # (not the digits of a name, x1, or of a model order, GARCH(1,1))."""
    keep = {}

    def hold(m):                               # a private-use character, no digit, stands for the order meanwhile
        k = chr(0xE000 + len(keep))
        keep[k] = m.group(0)
        return k
    t = _KEY_NUM.sub("#", _ORDER.sub(hold, text))
    for k, v in keep.items():
        t = t.replace(k, v)
    return t


def warning_lines(text: str) -> list[tuple[str, int]]:
    """(warning text, position of the end of its line) for each warning in one printed output: one per line from the
    first label (two in a printed list, each in its quotes), and the findings printed as dicts."""
    out, used = [], set()
    for m in _LABEL.finditer(text):
        ls = text.rfind("\n", 0, m.start()) + 1
        le = text.find("\n", m.start())
        le = len(text) if le < 0 else le
        prefix = text[ls:m.start()]
        q = prefix[-1:] if prefix[-1:] in ("'", '"') else ""
        if (ls in used and not q) or _CODE.search(prefix) or _NOT_A_WARNING.match(text, m.end(), le):
            continue
        end = text.find(q, m.end(), le) if q else -1
        if q and "{" in text[m.end():le]:
            continue                                   # a format string: "WARNING: {msg}"
        used.add(ls)
        w = text[m.start():end if end >= 0 else le].rstrip(" \t)]'\",")
        out.append((w, le))
    for d in _DICT_FINDING.finditer(text):
        le = text.find("\n", d.end())
        w = f"{d.group(1).upper()}: {d.group(3)}" + (f"\naction: {d.group(5)}" if d.group(5) else "")
        out.append((w, len(text) if le < 0 else le))
    return out


def warnings_in(printed_texts: list[str], final: str) -> list[dict]:
    """Each distinct warning (numbers replaced by #), how many times it was printed, and whether one of its numbers
    with 3 or more significant digits appears in the answer with the same value (shorter ones match by chance)."""
    ans = Pool([final])                         # 12,5% in the answer passes on 0.125 of a warning
    seen = {}
    for t in printed_texts:
        for line, le in warning_lines(t):
            act = None if "\naction: " in line else _ACTION.match(t, le)
            full = line + ("\n" + act.group(1).strip() if act else "")
            w = seen.setdefault(_wording(full), {"text": full[:400], "times": 0, "numbers_in_answer": []})
            w["times"] += 1
            for n in numbers(full):
                if n["sig"] >= 3 and any(ans.near(abs(v), 1e-9 * abs(v)) for v, _ in n["readings"]):
                    if n["text"] not in w["numbers_in_answer"]:
                        w["numbers_in_answer"].append(n["text"])
    return list(seen.values())


# ----------------------------------------------------------------------------------------------- audit
def audit(path, all_text: bool = False) -> dict:
    p = parts(path)
    final = p["all_text"] if all_text else p["final"]
    printed, inputs, read = Pool(p["printed"]), Pool(p["inputs"]), Pool(p["read"])
    rows, ties = [], []
    for n in numbers(final):
        if n["integer"] and not n["pct"] and all(abs(v) < 10 for v, _ in n["readings"]):
            continue
        cls = classify(n, printed, inputs, read, final[max(0, n["start"] - 24):n["start"]])
        row = {"number": n["text"], "class": cls, "sig": n["sig"],
               "context": final[max(0, n["start"] - 70):n["end"] + 40].replace("\n", " ")}
        if cls == "weak match":
            ex = _exact(n, printed)
            row["how"] = "same value" if ex else "rounding"
            row["chance"] = (EXACT_CHANCE if ex else ROUND_CHANCE).get(n["sig"], "")
        rows.append(row)
        t = tie(n, printed, cls == "no source")
        if t and not any((x["number"], x["printed"]) == (n["text"], t["printed"]) for x in ties):
            ties.append({"number": n["text"], **t, "context": row["context"]})
    ties.sort(key=lambda t: ("wrong", "not told", "right").index(t["side"]))
    notes = []
    if not p["events"]:
        notes.append("no event read: not a transcript, or an encoding the reader does not know (UTF-16 without BOM?)")
    elif not final:
        notes.append("no final answer found (the session may have ended on a tool call)")
    else:
        if p["longest_text_before"] > len(final):      # with --all-text the answer holds that text: never
            notes.append(f"a text before the last tool call ({p['longest_text_before']} characters) is longer than the "
                         "final answer: the answer may come before a last command (use --all-text)")
        if not rows:
            notes.append("the final answer has no number to audit")
    if p["requests"] >= 2:
        notes.append(f"{p['requests']} requests typed in this session (an answer to a question of the agent counts as "
                     "one): only the answer after the last tool call is audited (use --all-text for the others)")
    counts = {c: sum(r["class"] == c for r in rows) for c in ORDER}
    return {"file": str(path), "events": p["events"], "answer_chars": len(final), "tool_calls": p["tool_calls"],
            "outputs": len(p["printed"]), "notes": notes, "counts": counts, "numbers": rows,
            "arithmetic": arithmetic_signs(final, printed, read), "ties": ties,
            "warnings": warnings_in(p["printed"] + p["read_outputs"], final)}


def report(a: dict) -> str:
    L = [f"== {a['file']}",
         f"answer: {a['answer_chars']} characters; {a['tool_calls']} tool calls, {a['outputs']} Bash/PowerShell outputs",
         "This is a checklist for reading the answer; it does not judge the interpretation.",
         "numbers: " + ", ".join(f"{c} {a['counts'][c]}" for c in ORDER)]
    L += [f"note: {x}" for x in a["notes"]]
    ns = [r for r in a["numbers"] if r["class"] == "no source"]
    L.append(f"\n-- numbers with no source ({len(ns)}): read these first")
    L += [f"  {r['number']:>12}  | ...{r['context']}..." for r in ns]
    L.append(f"\n-- signs of arithmetic in the text ({len(a['arithmetic'])})")
    L += [f"  [{s['kind']}; " + ("rounds some printed value" if s["rounds_a_printed_value"] else "no printed value rounds to it")
          + f"] {s['number']}  | {s['sentence']}" for s in a["arithmetic"]]
    L.append(f"\n-- numbers rounded again from a printed number that ends in a 5 ({len(a['ties'])}): the printed text does "
             "not tell the last digit; compare it with the full value")
    L += [f"  {t['number']:>12}  from {t['printed']:g}: " + {
        "wrong": "the last digit looks wrong" + (f", unless the number comes from {t['other'][0]:.8g}, which rounds to it"
                                                 if t["other"] else ""),
        "right": "the last digit looks right",
        "not told": "no printed value tells the side" if not t["full"] else "the printed values near it are on both sides"}[t["side"]]
        + (f" (also printed: {', '.join(f'{q:.8g}' for q in t['full'])})" if t["full"] else "") + f"  | ...{t['context']}..."
        for t in a["ties"]]
    th = [r for r in a["numbers"] if r["class"] == "threshold"]
    L.append(f"\n-- thresholds ({len(th)}): a conventional level right after a comparison sign; one that is not the "
             "level of a test (a share, an error, an effect size) is a number to check")
    L += [f"  {r['number']:>12}  | ...{r['context']}..." for r in th]
    wk = [r for r in a["numbers"] if r["class"] == "weak match"]
    L.append(f"\n-- weak matches ({len(wk)}): the same value as, or a rounding of, some printed value, which numbers "
             "with this few digits also match by chance (the chance is the average over number forms; a round "
             "number matches less often); check the ones that carry the conclusion")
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
    ap.add_argument("--out", type=Path, metavar="FILE", help="write the report to FILE in UTF-8 instead of printing it")
    a = ap.parse_args(argv)
    out, code = [], 0
    for t in a.transcripts:
        try:
            x = audit(t, a.all_text)
        except Exception as e:  # noqa: BLE001  (one bad file must not stop the others; review r2, S3-5)
            print(f"cannot read {t}: {e}", file=sys.stderr)
            code = 2
            continue
        if not x["events"]:
            print(f"cannot read {t}: no event read", file=sys.stderr)
            code = 2
        out.append(x)
    # ASCII JSON: the same bytes through any stream (a "−" through a cp1252 pipe would become "?"; v2.12.12)
    text = json.dumps(out, ensure_ascii=True, indent=1) if a.json else "\n\n".join(report(x) for x in out)
    # a lone surrogate (a cut emoji, a file name that is not UTF-8) shows as \udcxx instead of stopping the report
    # (review r2 of v2.12.12, S3-3); the JSON already escapes it
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    if a.out:
        tmp = a.out.with_name(a.out.name + ".tmp")
        try:   # written whole or not at all: a temporary file beside it, renamed at the end (review r2, S3-2)
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.write(text + "\n")
            os.replace(tmp, a.out)
        except OSError as e:
            print(f"cannot write {a.out}: {e}", file=sys.stderr)
            try:
                tmp.unlink()
            except OSError:
                pass
            return 2
    else:
        print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
