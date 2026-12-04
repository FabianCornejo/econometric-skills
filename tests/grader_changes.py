"""Documented verdict changes of routing graders, so that the tests of older releases keep proving that nothing else
changed (the model of tests/skillmd_changes.py, lesson of v2.5.1).

v2.11.1 rewrote or widened review-optional-stopping, review-smoothed-backtest, review-automl-leaderboard and
causal-checklist-post-treatment. tests/data/v2111_grader_changes.json lists every stored sentence whose verdict
changed, with the old and new verdict and the reason; tests/test_v2111.py checks that the list is exact (each entry
does change, between the v2.11.0 patterns kept in tests/data/v2111_patterns_v2110.json and the current graders, and
no other stored sentence changes)."""
import json
from pathlib import Path

_DATA = json.loads((Path(__file__).resolve().parent / "data" / "v2111_grader_changes.json").read_text(encoding="utf-8"))
CHANGES = {(r["case"], r["text"]): r for r in _DATA["changes"]}


def as_before(case, pat, text):
    """The verdict an older test expects for `text`: the current grader's verdict, turned back to the old one only when
    the change is documented and the current verdict is the documented new one (an undocumented change shows)."""
    v = bool(pat.search(text))
    r = CHANGES.get((case, text))
    return r["old"] if r is not None and v == r["new"] else v


def undocumented(case, missed, passed):
    """From the lists of right answers refused (`missed`) and wrong ones accepted (`passed`) by an engine (JavaScript in
    the older tests), drop the documented changes; what is left is a change nobody wrote down."""
    return [[t for t in missed if not ((case, t) in CHANGES and CHANGES[(case, t)]["new"] is False)],
            [t for t in passed if not ((case, t) in CHANGES and CHANGES[(case, t)]["new"] is True)]]
