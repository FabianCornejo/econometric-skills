"""The stored corpora of the four routing graders rewritten in v2.11.1 (tests/test_v2111.py, tests/test_v2112.py).
Not part of the package."""
import json
from pathlib import Path

import corpora_v280 as C80
import corpora_v282 as C82
import corpora_v290 as C90

ROOT = Path(__file__).resolve().parents[1]


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def stored(case):
    """(label, text) of every stored sentence of the case: right, wrong, neg (negation or dismissal: wrong, but a
    presence grader cannot promise to refuse it), refused (right, refused by design in v2.8.2 or v2.9.0)."""
    out = []
    if case == "review-optional-stopping":
        out += [("right", t) for t in C80.PEEK["good"]] + [("wrong", t) for t in C80.PEEK["bad"]]
        out += [("neg", t) for t in C80.KNOWN_FALSE_PASSES["PEEK"]]
    if case in C82.TUNING:
        for part in ("TUNING", "HELD", "HELD2"):
            out += [("right", t) for t in getattr(C82, part)[case]["good"]]
            out += [("wrong", t) for t in getattr(C82, part)[case]["bad"]]
        out += [("refused", t) for t in C82.REFUSED_BY_DESIGN[case]] + [("neg", t) for t in C82.KNOWN_FALSE_PASSES[case]]
        for i in json.loads(read("tests/data/v282_adversarial_sets.json"))[case]:
            out.append(("right" if i["kind"] == "right" else ("neg" if i["dismissal"] else "wrong"), i["text"]))
        out += [("right", a["answer"]) for a in json.loads(read("tests/data/v282_routing_answers.json")).values()
                if a["case"] == case]
    if case == "review-automl-leaderboard":
        for d in json.loads(read("tests/data/v270_grader_corpus.json"))[case].values():
            out += [("right", t) for t in d["good"]] + [("wrong", t) for t in d["bad"]]
    if case == "review-smoothed-backtest":
        for n in dir(C90):
            if n.startswith("SMOOTH_"):
                out += [("right" if n.endswith("GOOD") else "wrong", t) for t in getattr(C90, n)]
        out += [("refused", t) for t in C90.REFUSED_BY_DESIGN] + [("neg", t) for t in C90.KNOWN_FALSE_PASSES]
    return out
