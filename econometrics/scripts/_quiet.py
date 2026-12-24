"""What a function prints about its warnings when it is called with show=False (v2.12.28).

Until v2.12.27, a function called with show=False printed nothing, and a warning it returned was then only in the
returned object: result["warnings"] for a dict, result.attrs["warnings"] for a table. A script that calls with
show=False and does not print that entry itself ran to the end with nothing on the screen about it. From v2.12.27
the four functions of reporting that return findings print them with show=False; this module does it for the
functions of the other modules that return warnings.

A function ends with

    return _quiet.tell(out, show, "inference.describe_dist")

and tell() returns `out` unchanged. With show=True it prints nothing: the function has printed what it prints. With
show=False and a call from the user's script, it prints:

  * one line with the function and the number of warnings it returned, and under it, in full, each warning whose
    text this function had not yet printed in full with show=False in this process. When the call returns more
    than it prints, the line says how many are printed below, how many have a text already printed, and how many
    are not printed because they are past the number below;
  * at most QUIET_MAX different texts of one kind of warning per function. The kind is the warning's code when it
    has one, and otherwise its message with every number replaced by "#", so that the same sentence with another
    estimate is the same kind. A number is a run of digits that is not part of a name: "x1" and "lag2" keep their
    digit, and the comma or the full stop after a number is not part of it. When a warning of a kind arrives after
    that many texts, one line says that the warnings of that kind are no longer printed in this process and where
    they are; that line is printed once for the function and the kind. A message that names its subject (a column,
    a pair of columns) is another kind for each name, so that number does not bound those; and for warnings kept
    by name (below) the name is part of the kind, so each model or series has its own five;
  * nothing for a call whose warnings were all printed before or are all past that number. So a loop that refits a
    model 400 times with show=False prints the first texts and one line, not 400 lines. The lines do not say which
    call they belong to: in a loop over columns, a warning whose message does not name the column cannot be told
    apart from the screen, and a column whose texts are those of an earlier column prints nothing.

A warning that is a dict (level, message, action, and a code when there is one) is printed as reporting prints a
finding: "LEVEL: message", "action: ..." and "code: ...". A warning that is a text is printed after "WARNING: ",
except a text that already starts with "NOTICE: " or "WARNING: ", which is printed as it is. A function that keeps
its warnings by name (risk.backtest_var by model, diagnostics.stationarity_many by series) has the name in front.

A call made by another function of the skill prints nothing here: the function the script called is the one that
speaks, with the warnings it returns. tell() sees such a call by the files of the frames above the function: when one
of them is a file of this folder, the call is internal (so a script kept in this folder counts as the skill, and its
calls print nothing here; and so does a function of the user's that a function of the skill calls, such as an
estimator handed to simulation.monte_carlo: a call it makes with show=False has a file of this folder above it).
The warnings of an internal call that the calling function does not pass on in its own `warnings` are, as before,
only in the result of the internal call.

The texts are recorded per process, after they were printed (the record is the keys of a dict). A process started
by fork starts with an empty record, as a new interpreter does. With several threads calling at once a text can be
printed more than once, and more than QUIET_MAX texts of a kind (no lock is taken); no warning is lost by it.

An error while the warnings are read or printed here does not reach the caller: tell() prints one line that says
so and returns the result, which the function had already built. What reporting prints for its own four functions is
described there (reporting._report_findings) and is not changed by this module: it prints one line per call.

Four functions (causal.dml_sensitivity, causal.dml_bounds, specification.oster, specification.ovb_bounds) also pass
each warning to warnings.warn, with show=True and with show=False, since before this version. They still do: with
show=False such a warning is now printed here as well, as with show=True it is printed by the function as well.
"""
from __future__ import annotations

import os
import re
import sys

import _console  # noqa: F401  (Windows-safe console output, see _console.py)

QUIET_MAX = 5               # with show=False, the texts of one kind that a function prints in full in a process
_SHOWN: dict = {}           # (function, kind) -> {(message, action): None}: those texts, in the order they were printed
_CAPPED: dict = {}          # (function, kind) -> None: the kinds whose line "no longer printed" was printed
if hasattr(os, "register_at_fork"):          # a process started by fork has printed nothing itself
    os.register_at_fork(after_in_child=lambda: (_SHOWN.clear(), _CAPPED.clear()))

def _folder(name: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.dirname(os.path.abspath(name))))


_HERE = _folder(__file__)
_IN_SKILL: dict = {}        # file name of a frame -> whether it is a file of this folder
# a number: digits (with "." or "," inside), an exponent, a sign in front, a "%" after; it ends on a digit, so the
# comma or the stop that follows stays, and it does not start inside a name or another number ("x1", "v2.12")
_NUM = re.compile(r"(?<![A-Za-z_\d.])[-+]?\d(?:[\d.,]*\d)?(?:[eE][-+]?\d+)?%?")
_LABELS = ("NOTICE: ", "WARNING: ")
_KIND_SHOWN = 70            # characters of the kind quoted in the line "no longer printed"


def _say(text: str = "") -> None:
    """print(); a line the output stream cannot encode is printed with the characters it lacks as escapes instead of
    raising (the same as reporting._out, which this module does not import: reporting is not a dependency of the
    estimation modules)."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            escaped = str(text).encode(enc, "backslashreplace").decode(enc)
        except (LookupError, TypeError):        # the stream's `encoding` is not the name of a codec
            escaped = str(text).encode("ascii", "backslashreplace").decode("ascii")
        print(escaped)


def _internal(frame) -> bool:
    """Whether a frame above `frame` (the function that called tell) runs a file of this folder."""
    f = frame.f_back
    while f is not None:
        name = f.f_code.co_filename
        inside = _IN_SKILL.get(name)
        if inside is None:
            try:                                # "<stdin>", "<string>": code typed or passed with -c, not a file
                inside = not name.startswith("<") and _folder(name) == _HERE
            except (OSError, TypeError, ValueError):
                inside = False
            _IN_SKILL[name] = inside
        if inside:
            return True
        f = f.f_back
    return False


def _as_list(ws) -> list:
    """The warnings of one place as a list: a text or a finding alone is one warning."""
    if ws is None:
        return []
    if isinstance(ws, (str, bytes, dict)):
        return [ws]
    try:
        return list(ws)
    except TypeError:
        return [ws]


def _entries(result, warnings_, where=None):
    """(where the warnings are, [(name or None, warning), ...]) of a result, or of `warnings_` when it is given."""
    place = "the returned object"
    if warnings_ is None:
        if isinstance(result, dict):
            warnings_, place = result.get("warnings"), 'result["warnings"]'
        else:
            attrs = getattr(result, "attrs", None)
            if isinstance(attrs, dict):
                warnings_, place = attrs.get("warnings"), 'result.attrs["warnings"]'
    if where is not None:
        place = where
    if isinstance(warnings_, dict) and "message" not in warnings_:           # by name: {name: warnings}
        return place, [(str(k), w) for k, ws in warnings_.items() for w in _as_list(ws)]
    return place, [(None, w) for w in _as_list(warnings_)]


def _text(w):
    """(message, action or None, code or None, level or None) of one warning."""
    if isinstance(w, dict):
        code = w.get("code")
        return (str(w.get("message", "")), None if w.get("action") is None else str(w.get("action")),
                None if code is None else str(code), str(w.get("level") or "warning"))
    return str(w), None, None, None


def _print_one(name, w, indent: str) -> None:
    message, action, code, level = _text(w)
    front = f"({name}) " if name is not None else ""
    if level is None:
        label = next((lab for lab in _LABELS if message.startswith(lab)), None)
        _say(f"{indent}{label}{front}{message[len(label):]}" if label
             else f"{indent}WARNING: {front}{message}")
        return
    _say(f"{indent}{level.upper()}: {front}{message}")
    if action is not None:
        _say(f"{indent}  action: {action}")
    if code:
        _say(f"{indent}  code: {code}")


def tell(result, show, func: str, warnings_=None, indent: str = "  ", where: str | None = None):
    """Print the warnings of `result` when the function `func` ("module.function") was called with show=False from
    outside the skill, as the text at the top of this module says, and return `result` unchanged.

    result:    what the function returns. Its warnings are result["warnings"] (a dict) or result.attrs["warnings"]
               (a table); a list of texts or of dicts, or a dict of such lists by name.
    show:      the function's own `show`. With a true value nothing is printed here.
    func:      "module.function", printed in the line of the call and the key of the record of printed texts.
    warnings_: the warnings, for a function that returns them in another place (diagnostics.stationarity_many
               returns them joined in a column; multivariate.svar_sign under "warning" when no rotation is kept).
    where:     that other place, in the words the printed lines use for it.
    Call it in the function itself, at its `return`: the frame that calls tell() is taken as the function's."""
    if show:
        return result
    try:
        place, entries = _entries(result, warnings_, where)
        if not entries:
            return result
        getframe = getattr(sys, "_getframe", None)
        if getframe is not None and _internal(getframe(1)):
            return result
        _tell(func, place, entries, indent)
    except Exception as e:  # noqa: BLE001  (the result is built: an error here must not cost the caller the result)
        try:
            _say(f"{indent}{func} (show=False): its warnings could not be printed here ({type(e).__name__}); they "
                 "are in the returned object")
        except Exception:  # noqa: BLE001
            pass
    return result


def _tell(func: str, place: str, entries: list, indent: str) -> None:
    full, capped, new, seen, past = [], [], {}, 0, 0
    for name, w in entries:
        message, action, code, _ = _text(w)
        kind = code if code else _NUM.sub("#", message)
        key, text = (func, kind if name is None else f"({name}) {kind}"), (name, message, action)
        if text in _SHOWN.get(key, ()) or text in new.get(key, ()):
            seen += 1
        elif len(_SHOWN.get(key, ())) + len(new.get(key, ())) < QUIET_MAX:
            full.append((name, w))
            new.setdefault(key, {})[text] = None
        else:
            past += 1
            if key not in _CAPPED and key not in capped:
                capped.append(key)
    if full:
        n = len(entries)
        if len(full) == n:
            head = f"returned {n} warning{'s' if n != 1 else ''}:"
        else:
            head = (f"returned {n} warnings; {len(full)} printed below"
                    + (f", {seen} with a text already printed" if seen else "")
                    + (f", {past} not printed (past the {QUIET_MAX} texts of a kind)" if past else "")
                    + f"; all are in {place}:")
        _say(f"{indent}{func} (show=False) {head}")
        for name, w in full:
            _print_one(name, w, indent + "  ")
    for key in capped:
        kind = key[1]
        for lab in _LABELS:                      # a text with its own label: the line of a kind is not a warning line
            kind = kind.replace(lab, "", 1)
        _say(f"{indent}{func} (show=False): {QUIET_MAX} texts of this kind of warning were printed in full; the next "
             f"ones are not printed in this process and are in {place}. Kind: "
             + (kind if len(kind) <= _KIND_SHOWN else kind[:_KIND_SHOWN] + "..."))
    for key, texts in new.items():
        _SHOWN.setdefault(key, {}).update(texts)
    for key in capped:
        _CAPPED[key] = None
