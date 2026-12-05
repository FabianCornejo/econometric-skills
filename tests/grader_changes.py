"""Documented verdict changes of routing graders, so that the tests of older releases keep proving that nothing else
changed (the model of tests/skillmd_changes.py, lesson of v2.5.1).

v2.11.1 rewrote or widened review-optional-stopping, review-smoothed-backtest, review-automl-leaderboard and
causal-checklist-post-treatment; v2.11.2 rewrote review-smoothed-backtest again (by sentence, anchored on the smoothed
estimate and the future it uses) and removed the v2.8.2 global guard of review-automl-leaderboard. Each release lists
every stored sentence whose verdict changed, with the old and new verdict and the reason
(tests/data/v2111_grader_changes.json, tests/data/v2112_grader_changes.json); tests/test_v2111.py and
tests/test_v2112.py check that their list is exact.

as_before(case, pat, text) gives the verdict an older test expects: the current verdict with the documented changes of
every release after `at` undone, newest first (default: before v2.11.1, the state the tests of v2.11.0 and older
pin)."""
import json
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "data"


def _load(name):
    return {(r["case"], r["text"]): r for r in json.loads((_DIR / name).read_text(encoding="utf-8"))["changes"]}


RELEASES = (((2, 11, 1), _load("v2111_grader_changes.json")), ((2, 11, 2), _load("v2112_grader_changes.json")))
CHANGES = RELEASES[0][1]          # v2.11.1 (kept under this name for tests/test_v2111.py)
CHANGES_2112 = RELEASES[1][1]


def _vt(at):
    t = tuple(int(p) for p in str(at).split("."))
    return t + (0,) * (3 - len(t))


def as_before(case, pat, text, at="2.11.0"):
    """The verdict an older test expects for `text`: the current grader's verdict, turned back release by release
    (newest first, for every release after `at`) only when the change is documented and the verdict at that point is
    the documented new one (an undocumented change shows)."""
    v = bool(pat.search(text))
    for ver, ch in reversed(RELEASES):
        if ver > _vt(at):
            r = ch.get((case, text))
            if r is not None and v == r["new"]:
                v = r["old"]
    return v


def undocumented(case, missed, passed, at="2.11.0"):
    """From the lists of right answers refused (`missed`) and wrong ones accepted (`passed`) by an engine (JavaScript in
    the older tests), drop the documented changes of every release after `at`; what is left is a change nobody wrote
    down."""
    chs = [ch for ver, ch in RELEASES if ver > _vt(at)]
    return [[t for t in missed if not any((case, t) in ch and ch[(case, t)]["new"] is False for ch in chs)],
            [t for t in passed if not any((case, t) in ch and ch[(case, t)]["new"] is True for ch in chs)]]
