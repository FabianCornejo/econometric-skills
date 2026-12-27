"""A printed number that ends in a 5 put there by rounding shows on which side of the half the value is (v2.12.33,
scripts/_ties.py), in the result line and the table of proportion_ci of inference and in reporting.regression_table.
The reference is decimal arithmetic on the value, not the rule of the module.

Run from the repository root:  python3 tests/test_ties.py
"""
import contextlib
import io
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import _ties  # noqa: E402
import inference  # noqa: E402
import reporting  # noqa: E402

ok = []


def check(name, cond, info=""):
    try:
        cond = cond() if callable(cond) else cond
        info = info() if callable(info) else info
    except Exception as e:  # noqa: BLE001
        cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def half_up(x, places):
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)


def printed(f, *a, **k):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        r = f(*a, **k)
    return r, b.getvalue()


# ------------------------------------------------------------------ the seven answers of the validation sessions
for release, value, places, now, cut, right in (
        ("v2.12.24", 0.954, 2, "0.954", 1, "1.0"), ("v2.12.25", 0.086470, 4, "0.08647", 3, "0.086"),
        ("v2.12.26 to v2.12.29", 0.72482, 3, "0.7248", 2, "0.72"), ("v2.12.31", 0.757506, 4, "0.75751", 3, "0.758")):
    check(f"{release}: {value} to {places} decimals prints as {now}, and cut to {cut} it is {right}",
          lambda: _ties.fixed(value, places) == now and str(half_up(now, cut)) == right == str(half_up(value, cut)),
          lambda: _ties.fixed(value, places))

# ------------------------------------------------------------------ one check for each kind of number
for what, got, want in (
        ("a 5 and a zero put by rounding (0.4496 to 3 decimals)", lambda: _ties.fixed(0.4496, 3), "0.4496"),
        ("a 5 put by rounding down (0.7252)", lambda: _ties.fixed(0.7252, 3), "0.7252"),
        ("two digits more when one still ends in a 5 (0.72454 to 3)", lambda: _ties.fixed(0.72454, 3), "0.72454"),
        ("the value is the number printed: nothing added", lambda: _ties.fixed(0.725, 3), "0.725"),
        ("the value is the number printed, with zeros after it", lambda: _ties.fixed(0.75, 4), "0.7500"),
        ("no 5 at the end: as before", lambda: _ties.fixed(0.72431, 3), "0.724"),
        ("a 5 that is not the last digit: as before", lambda: _ties.fixed(0.7514, 3), "0.751"),
        ("a negative number", lambda: _ties.fixed(-0.72482, 3), "-0.7248"),
        ("zero", lambda: _ties.fixed(0.0, 3), "0.000"),
        ("the only digit is a 5 before the point (4.9996): left alone", lambda: _ties.fixed(4.9996, 3), "5.000"),
        ("... and -4.9996 too: the sign is not a digit", lambda: _ties.fixed(-4.9996, 3), "-5.000"),
        ("the only digit is a 5 after the point (0.0496 to 2)", lambda: _ties.fixed(0.0496, 2), "0.0496"),
        ("a 5 before the point after another digit (14.9996)", lambda: _ties.fixed(14.9996, 3), "14.9996"),
        ("at most four digits more: a value that needs them (0.7250003)", lambda: _ties.fixed(0.7250003, 3), "0.7250003"),
        ("a value nearer the half than four digits show (0.72500000001): as before", lambda: _ties.fixed(0.72500000001, 3), "0.725"),
        ("significant digits: the limit of v2.12.31", lambda: _ties.general(0.7575059933447592, 4), "0.75751"),
        ("significant digits: a whole number (1234.6)", lambda: _ties.general(1234.6, 4), "1234.6"),
        ("significant digits: a whole number that ends in a 5 and a zero (1249.6)", lambda: _ties.general(1249.6, 4), "1249.6"),
        ("significant digits: a number printed with an exponent (12345.6)", lambda: _ties.general(12345.6, 4), "12346"),
        ("significant digits: a small number with an exponent (1.23464e-07)", lambda: _ties.general(1.23464e-07, 4), "1.2346e-07"),
        ("significant digits: a lone 5 (4.9999 to 4 is 5)", lambda: _ties.general(4.99996, 4), "5"),
        ("a whole value is itself (1235)", lambda: _ties.general(1235, 4), "1235"),
        ("a numpy float32 is read as the number it holds", lambda: _ties.fixed(np.float32(0.5), 3), "0.500")):
    check(what, lambda: got() == want, got)

# ------------------------------------------------------------------ rounding the text = rounding the value
rng = np.random.default_rng(21233)
for d in (3, 4):
    X = [int(i) / 10 ** 9 for i in rng.integers(0, 10 ** 9, 20000)]
    T = [_ties.fixed(x, d) for x in X]
    near = [x for x, t in zip(X, T) if len(t) - 2 == d and t.rstrip("0").endswith("5") and Decimal(t) != Decimal(repr(x))]
    bad = [(x, t, c) for x, t in zip(X, T) if x not in near for c in range(0, d) if half_up(t, c) != half_up(repr(x), c)]
    old = sum(half_up(f"{x:.{d}f}", d - 1) != half_up(repr(x), d - 1) for x in X)
    longer = sum(len(t) - 2 > d for t in T)
    check(f"{d} decimals, 20000 values: rounding the text again to any fewer decimals gives the rounding of the value (the "
          "plain format fails in more than 3% of them with one decimal cut)",
          not bad and old > 600 and len(near) <= 3, (bad[:3], old, len(near)))
    check(f"{d} decimals: between 8% and 14% of the numbers get more digits, and every other text is the plain one",
          0.08 * 20000 < longer < 0.14 * 20000
          and all(t == f"{x:.{d}f}" for x, t in zip(X, T) if len(t) - 2 == d), longer)
XG = [float(m) * 10.0 ** int(k) for m, k in zip(rng.uniform(1, 10, 20000), rng.integers(-8, 9, 20000))]


def sig(x, k):
    x = Decimal(x)
    return x.quantize(Decimal(1).scaleb(x.adjusted() - k + 1), ROUND_HALF_UP)


beyond = set()


def bad_general():
    out = []
    for x in XG:
        t = _ties.general(x, 4)
        if t == f"{x:.4g}" and _ties._ends_in_a_tie(t):
            beyond.add(x)          # nearer the half than four digits more can show
            continue
        for k in (2, 3):
            if Decimal(sig(t, k)) != Decimal(sig(repr(x), k)):
                out.append((x, t, k))
    return out


check("4 significant digits, 20000 values from 1e-8 to 1e9: rounding the text to 2 or 3 significant digits gives the "
      "rounding of the value (but for the values nearer the half than four digits more show, at most 5)",
      lambda: not bad_general() and len(beyond) <= 5, lambda: (bad_general()[:3], len(beyond)))

# ------------------------------------------------------------------ inference
r, out = printed(inference.proportion_ci, 12, 12)
check("proportion_ci(12, 12): the result line and the table show 0.75751, and no line has 0.7575 alone",
      lambda: "proportion: 1, 95% CI [0.75751, 1]  (n = 12)" in out and re.search(r"wilson\s+0\.75751\s+1\.0000", out)
      and not re.search(r"0\.7575(?!\d)", out), out)
check("... the numbers returned are the full ones, and the table returned is a table of numbers",
      lambda: abs(r["ci_low"] - 0.7575059933447592) < 1e-15 and r["table"].loc["wilson", "ci_low"] == r["ci_low"]
      and r["table"].dtypes.map(lambda t: t.kind == "f").all(), r)
r, out = printed(inference.proportion_ci, 37, 50)
check("proportion_ci(37, 50): the lower limit 0.604468 prints as 0.60447 (60.4%, not 60.5%)",
      lambda: abs(r["ci_low"] - 0.604468) < 5e-7 and "[0.60447, " in out and re.search(r"wilson\s+0\.60447", out)
      and str(half_up(Decimal("0.60447") * 100, 1)) == "60.4", out)
r, out = printed(inference.proportion_test, 12, 12, 0.5)
check("proportion_test prints the same limit in its result line", lambda: "95% CI [0.75751, 1]" in out, out)
r, out = printed(inference.proportion_ci, 47, 120)
check("proportion_ci(47, 120), where no limit of the result line is a tie, prints that line as v2.12.32 did",
      lambda: f"proportion: {47 / 120:.4g}, 95% CI [{r['ci_low']:.4g}, {r['ci_high']:.4g}]  (n = 120)" in out, out)
check("a limit that is not finite prints as before", lambda: [inference._fmt(v) for v in (None, np.nan, np.inf, -np.inf)]
      == ["nan", "nan", "inf", "-inf"], lambda: [inference._fmt(v) for v in (None, np.nan, np.inf, -np.inf)])

# ------------------------------------------------------------------ regression_table
raw = pd.DataFrame({"coef": [0.72482, -0.72482, 0.1204, 0.725, 4.5496e-05, 1.2346e7], "se": [0.13046, 0.04449, 0.0301, 0.0125, 1e-05, 2.0e6],
                    "p": [0.001, 0.2, 0.03, 0.5, 0.06, 0.0]}, index=["b", "neg", "plain", "exact", "small", "large"])


def table(*a, **k):
    """The table, or an empty one with the error in its only column, so that a check fails and does not stop the file."""
    try:
        return reporting.regression_table(*a, **k)
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame({"(1)": [f"{type(e).__name__}: {e}"]})


tab = table({"(1)": raw})
col = list(tab["(1)"])
check("regression_table without digits: 0.7248 where the coefficient is 0.72482, with its stars, and -0.7248",
      lambda: tab.loc["b", "(1)"] == "0.7248***" and tab.loc["neg", "(1)"] == "-0.7248", col)
check("... a standard error of 0.13046 is (0.130) as before, and 0.04449 is (0.044)",
      lambda: col[1] == "(0.130)" and col[3] == "(0.044)", col)
check("... a cell that is no tie, and a coefficient that is 0.725 itself, print as before",
      lambda: tab.loc["plain", "(1)"] == "0.120**" and tab.loc["exact", "(1)"] == "0.725" and col[7] == "(0.013)", col)
check("... a number printed with an exponent has the side of the tie too",
      lambda: tab.loc["small", "(1)"] == "4.5496e-05*" and tab.loc["large", "(1)"] == "1.23e+07***", col)
check("... a standard error that is a tie has its side shown too (0.13046 to 3 is 0.130; 0.13548 is 0.1355, then 0.13548)",
      lambda: list(table({"(1)": raw.assign(se=0.13548)})["(1)"])[1] == "(0.13548)",
      lambda: list(table({"(1)": raw.assign(se=0.13548)})["(1)"])[:2])
three = table({"(1)": raw}, digits=3)
check("digits=3 gives 3 decimals in every cell, the text of v2.12.32",
      lambda: list(three["(1)"])[:12] == ["0.725***", "(0.130)", "-0.725", "(0.044)", "0.120**", "(0.030)", "0.725", "(0.013)",
                                         "4.55e-05*", "(1.00e-05)", "1.23e+07***", "(2.00e+06)"], list(three["(1)"]))
check("digits=4 is taken as given", lambda: reporting.regression_table({"(1)": raw}, digits=4).loc["b", "(1)"] == "0.7248***"
      and reporting.regression_table({"(1)": raw * 1.0}, digits=2).loc["b", "(1)"] == "0.72***")


def fitted(target):
    """A regression whose R-squared is `target`: y = a x + b e, with x and e orthogonal, centred and of unit length."""
    q, _ = np.linalg.qr(np.column_stack([np.ones(40), np.random.default_rng(5).normal(size=(40, 2))]))
    d = pd.DataFrame({"x": q[:, 1], "y": np.sqrt(target) * q[:, 1] + np.sqrt(1 - target) * q[:, 2]})
    return smf.ols("y ~ x", d).fit()


m = fitted(0.4496)
check("R-squared: 0.4496 prints as 0.4496 without digits and as 0.450 with digits=3",
      lambda: abs(m.rsquared - 0.4496) < 1e-12
      and reporting.regression_table({"(1)": m}).loc["R-squared", "(1)"] == "0.4496"
      and reporting.regression_table({"(1)": m}, digits=3).loc["R-squared", "(1)"] == "0.450",
      lambda: (m.rsquared, list(reporting.regression_table({"(1)": m})["(1)"])))
check("exponentiate=True: the tie is judged on the number printed (exp(b) = 0.72482)",
      lambda: reporting.regression_table({"(1)": pd.DataFrame({"coef": [np.log(0.72482)], "se": [0.1], "p": [0.5]}, index=["b"])},
                                         exponentiate=True).loc["b", "(1)"] == "0.7248")

# ------------------------------------------------------------------ the two requests of tools/usage_cases.json (R1, R2)
cases = json.loads((ROOT / "tools" / "usage_cases.json").read_text(encoding="utf-8"))["cases"]
lo, hi = inference.proportion_ci(153, 225, show=False)["table"].loc["wilson", ["ci_low", "ci_high"]]
check("case R1 exercises the tie: both Wilson limits of 153 in 225 are 61.6% and 73.7%, and 61.7% and 73.8% when rounded from "
      "4 decimals", lambda: [str(half_up(100 * v, 1)) for v in (lo, hi)] == ["61.6", "73.7"]
      and [str(half_up(half_up(v, 4) * 100, 1)) for v in (lo, hi)] == ["61.7", "73.8"] and "153 de 225" in cases["R1"]["prompt"], (lo, hi))
diff = Decimal(28 - 17) / Decimal(101 + 56 + 28 + 17) * 100
check("case R2 exercises the tie: 28 - 17 of 202 is 5.4 points, and 5.5 when rounded from 5.45",
      lambda: str(half_up(diff, 1)) == "5.4" and str(half_up(half_up(diff, 2), 1)) == "5.5"
      and all(re.search(rf"\b{k}\b", cases["R2"]["prompt"]) for k in (202, 101, 56, 28, 17)), diff)


def grade(case, text):
    c = cases[case]
    return all(re.search(x, text) for x in c["expect"]) and not re.search(c["forbid"], text)


check("their grade G4: the right last digit passes, the wrong one fails, and so does an answer with neither limit",
      lambda: grade("R1", "De 61,6% a 73,7%.") and grade("R1", "[61,65%; 73,75%], ou 62% a 74%") and not grade("R1", "De 61,7% a 73,8%.")
      and not grade("R1", "68%") and grade("R2", "+5,4 p.p.") and grade("R2", "5,45 pontos") and not grade("R2", "+5,5 p.p."))
src = (ROOT / "econometrics" / cases["R1"]["inject"]["file"]).read_text(encoding="utf-8")
inj = cases["R1"]["inject"]
off = {}
exec(compile(src.replace(inj["old"], inj["new"]), "ties_off", "exec"), off)  # noqa: S102  (the injected line of the case)
check("the arm injected turns the rule off and nothing else: every number prints as the plain format prints it",
      lambda: src.count(inj["old"]) == 1 and inj == cases["R2"]["inject"]
      and all(off["fixed"](x, 3) == f"{x:.3f}" and off["general"](x, 4) == f"{x:.4g}" for x in XG))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
