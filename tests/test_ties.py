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
import types
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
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
        ("every longer text ends in a 5 too: the shortest that says it all, and not 0.725 (0.7245)", lambda: _ties.fixed(0.7245, 3), "0.7245"),
        ("... with two digits more (0.72545)", lambda: _ties.fixed(0.72545, 3), "0.72545"),
        ("every longer text ends in a 5 and none is the value: the shortest whose 5 goes up rightly (5/11)", lambda: _ties.general(5 / 11, 4), "0.454545"),
        ("... 0.5455 is above 6/11 and would go up wrongly: 0.54545", lambda: _ties.general(6 / 11, 4), "0.54545"),
        ("... and a negative one", lambda: _ties.general(-5 / 11, 4), "-0.454545"),
        ("... above 10000 (12345.45 to 4 is 1.235e+04)", lambda: _ties.general(12345.45, 4), "12345"),
        ("... with an exponent (1.2445e-07)", lambda: _ties.general(1.2445e-07, 4), "1.2445e-07"),
        ("... negative", lambda: _ties.fixed(-0.7245, 3), "-0.7245"),
        ("... in significant digits: the mean 123.45 is not 123.5", lambda: _ties.general(123.45, 4), "123.45"),
        ("significant digits: a negative tie (-0.86647 to 4 is -0.8665)", lambda: _ties.general(-0.86647, 4), "-0.86647"),
        ("significant digits: the limit of v2.12.31", lambda: _ties.general(0.7575059933447592, 4), "0.75751"),
        ("significant digits: a whole number (1234.6)", lambda: _ties.general(1234.6, 4), "1234.6"),
        ("significant digits: a whole number that ends in a 5 and a zero (1249.6)", lambda: _ties.general(1249.6, 4), "1249.6"),
        ("significant digits: a number printed with an exponent (12345.6)", lambda: _ties.general(12345.6, 4), "12346"),
        ("significant digits: a small number with an exponent (1.23464e-07)", lambda: _ties.general(1.23464e-07, 4), "1.2346e-07"),
        ("significant digits: a lone 5 (4.9999 to 4 is 5)", lambda: _ties.general(4.99996, 4), "5"),
        ("a whole value is itself (1235)", lambda: _ties.general(1235, 4), "1235"),
        ("a 0-d array is read as its number, to decimals", lambda: _ties.fixed(np.array(0.72482), 3), "0.7248"),
        ("... and to significant digits", lambda: _ties.general(np.array(0.7575059933447592), 4), "0.75751"),
        ("a numpy float32 is read as the number it holds", lambda: _ties.fixed(np.float32(0.5), 3), "0.500")):
    check(what, lambda: got() == want, got)

# ------------------------------------------------------------------ rounding the text = rounding the value
def near_half(x, d):
    """The value is a half of some number of decimals below d, or nearer one than d + 4 decimals show (read on the value)."""
    v = abs(Decimal(repr(x)))
    return any(abs(v.scaleb(c) % 1 - Decimal("0.5")).scaleb(-c) < Decimal(5).scaleb(-d - 5) for c in range(d))


def misread(x, text):
    """The numbers of decimals below those of the text at which rounding the text does not give the rounding of the value."""
    return [c for c in range(len(text.partition(".")[2])) if half_up(text, c) != half_up(repr(x), c)]


def rounded(q, c):
    """The fraction q >= 0 to c decimals, a half up, in whole numbers."""
    return (2 * q.numerator * 10 ** c + q.denominator) // (2 * q.denominator)


rng = np.random.default_rng(21233)
for d in (3, 4):
    X = [int(i) / 10 ** 9 for i in rng.integers(0, 10 ** 9, 20000)]
    T = [_ties.fixed(x, d) for x in X]
    near = [x for x in X if near_half(x, d)]
    bad = [(x, t) for x, t in zip(X, T) if misread(x, t) and not near_half(x, d)]
    old = sum(half_up(f"{x:.{d}f}", d - 1) != half_up(repr(x), d - 1) for x in X)
    longer = sum(len(t) - 2 > d for t in T)
    check(f"{d} decimals, 20000 values: rounding the text again to any fewer decimals gives the rounding of the value (the "
          "plain format fails in more than 3% of them with one decimal cut)",
          not bad and old > 600 and len(near) <= 3, (bad[:3], old, len(near)))
    check(f"{d} decimals: between 8% and 14% of the numbers get more digits, and every other text is the plain one",
          0.08 * 20000 < longer < 0.14 * 20000
          and all(t == f"{x:.{d}f}" for x, t in zip(X, T) if len(t) - 2 == d), longer)
grid = [(i / 10 ** k, k) for k in (4, 5) for i in range(10 ** k)]          # every value of 4 and of 5 decimals
bad = [(x, _ties.fixed(x, 3)) for x, k in grid if misread(x, _ties.fixed(x, 3))]
old = sum(bool(misread(x, f"{x:.3f}")) for x, _ in grid)
check("3 decimals, every value of 4 and of 5 decimals between 0 and 1, none left out: the text rounded again to any fewer "
      "decimals gives the rounding of the value (the plain format fails in more than 4%)",
      not bad and old > 0.04 * len(grid), (bad[:3], len(bad), old, len(grid)))
bad, long_, old = [], 0, 0
shares = [(k, n) for n in range(2, 201) for k in range(1, n)]
for k, n in shares:
    q, s_ = Fraction(k, n), _ties.general(k / n, 4)
    dec = Decimal(s_)
    places = max(0, -dec.as_tuple().exponent)
    if any(rounded(Fraction(dec), c) != rounded(q, c) for c in range(places)):
        bad.append((k, n, s_))
    plain = Decimal(f"{k / n:.4g}")
    old += any(rounded(Fraction(plain), c) != rounded(q, c) for c in range(max(0, -plain.as_tuple().exponent)))
    long_ = max(long_, len(dec.as_tuple().digits))
check("4 significant digits, every share k/n with n from 2 to 200 (19900), against the exact fraction: rounded again to any "
      "fewer decimals, no text misleads (the plain format does in more than 500), and none has more than 7 digits",
      not bad and old > 500 and long_ <= 7, (bad[:3], len(bad), old, long_, len(shares)))
means = [int(s) / 200 for s in rng.integers(2000, 20000, 18000)]           # means of 200 whole numbers from 10 to 100
bad = [(x, _ties.general(x, 4)) for x in means if half_up(_ties.general(x, 4), 1) != half_up(repr(x), 1)]
old = sum(half_up(f"{x:.4g}", 1) != half_up(repr(x), 1) for x in means)
check("4 significant digits, 18000 means of 200 whole numbers from 10 to 100: rounded again to one decimal, no text misleads "
      "(the plain format does in more than 300)", not bad and old > 300, (bad[:3], len(bad), old))
XG = [float(m) * 10.0 ** int(k) for m, k in zip(rng.uniform(1, 10, 20000), rng.integers(-8, 9, 20000))]


def sig(x, k):
    x = Decimal(x)
    return x.quantize(Decimal(1).scaleb(x.adjusted() - k + 1), ROUND_HALF_UP)


def bad_general():
    return [(x, _ties.general(x, 4), k) for x in XG for k in (2, 3)
            if Decimal(sig(_ties.general(x, 4), k)) != Decimal(sig(repr(x), k))
            and not near_half(float(Decimal(repr(x)).scaleb(-Decimal(repr(x)).adjusted())), 3)]


check("4 significant digits, 20000 values from 1e-8 to 1e9: rounding the text to 2 or 3 significant digits gives the "
      "rounding of the value", lambda: not bad_general(), lambda: bad_general()[:3])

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
line = {"method": "m", "estimand": "e", "n": 9, "estimate": -0.86647, "ci_low": -1234.6, "ci_high": 2249.6}
_, out = printed(inference._print, line)
check("the result line shows the side in the estimate and in both limits, negative and above 1000 too",
      lambda: "e: -0.86647, 95% CI [-1234.6, 2249.6]  (n = 9)" in out, out)
r, out = printed(inference.one_sample, [123] * 11 + [124] * 9, mu0=120)
check("one_sample: the mean 123.45 of 20 whole numbers prints as 123.45 (it was 123.5)",
      lambda: abs(r["estimate"] - 123.45) < 1e-12 and "mean: 123.45, " in out, out)
r, out = printed(inference.proportion_ci, 7, 40)
check("proportion_ci(7, 40): the table shows the side of both Wilson limits, 0.0874541 and 0.31949990, which are below 0.5",
      lambda: abs(r["ci_low"] - 0.0874541) < 5e-8 and abs(r["ci_high"] - 0.3194999) < 5e-8
      and re.search(r"(?m)^wilson\s+0\.087454\s+0\.3194999\s", out), out)
r, out = printed(inference.proportion_ci, 15, 32)
cells = {ln.split()[0]: ln.split()[1:] for ln in out.splitlines() if ln.split() and ln.split()[0] in r["table"].index}
check("proportion_ci(15, 32): in the table every method and the width have the side shown, and the other cells 4 decimals",
      lambda: cells == {m: [_ties.fixed(v, 4) for v in r["table"].loc[m]] for m in r["table"].index}
      and any(len(v) > 6 for m, row in cells.items() if m != "wilson" for v in row[:2]) and any(len(row[2]) > 6 for row in cells.values()),
      out)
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
both = types.SimpleNamespace(nobs=50, rsquared=0.4496, rsquared_adj=0.4396, prsquared=0.12346)
check("adjusted and pseudo R-squared have the side of a tie shown too, and with digits given they have 3 decimals",
      lambda: reporting._fit_stats(types.SimpleNamespace(nobs=50, rsquared=0.31246, rsquared_adj=0.30454, prsquared=0.12548), True)
      == {"Observations": "50", "R-squared": "0.312", "Adj. R-squared": "0.30454", "Pseudo R-squared": "0.12548"}
      and reporting._fit_stats(types.SimpleNamespace(nobs=50, rsquared=0.4496, rsquared_adj=0.4496, prsquared=0.4496), True)
      == {"Observations": "50", **{k: "0.4496" for k in ("R-squared", "Adj. R-squared", "Pseudo R-squared")}}
      and reporting._fit_stats(both, False)
      == {"Observations": "50", "R-squared": "0.450", "Adj. R-squared": "0.440", "Pseudo R-squared": "0.123"})
big = pd.DataFrame({"coef": [1.2346e7, 1.2546e7, 210.7246], "se": [1.4546e6, 1.4546e6, 321.12482], "p": [0.5] * 3}, index=list("abc"))
check("a large number with an exponent and a standard error above 100 have the side shown",
      lambda: list(table({"(1)": big})["(1)"])[:6] == ["1.23e+07", "(1.4546e+06)", "1.2546e+07", "(1.4546e+06)", "210.7246", "(321.1248)"],
      lambda: list(table({"(1)": big})["(1)"])[:6])
check("exponentiate=True: a standard error of the transformed coefficient that is a tie, and a small negative coefficient",
      lambda: list(table({"(1)": pd.DataFrame({"coef": [np.log(2)], "se": [0.31249], "p": [0.5]}, index=["b"])}, exponentiate=True)["(1)"])[:2]
      == ["2.000", "(0.62498)"]
      and list(table({"(1)": pd.DataFrame({"coef": [-4.5496e-05], "se": [0.1], "p": [0.5]}, index=["b"])})["(1)"])[0] == "-4.5496e-05",
      lambda: (list(table({"(1)": pd.DataFrame({"coef": [np.log(2)], "se": [0.31249], "p": [0.5]}, index=["b"])}, exponentiate=True)["(1)"])[:2],
               list(table({"(1)": pd.DataFrame({"coef": [-4.5496e-05], "se": [0.1], "p": [0.5]}, index=["b"])})["(1)"])[:1]))
check("digits=0 is not read as the default: it stops, as in v2.12.32",
      lambda: "ValueError" in table({"(1)": raw}, digits=0)["(1)"][0], lambda: table({"(1)": raw}, digits=0)["(1)"][0])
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
