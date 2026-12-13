"""Tests of risk.py functions changed from v2.12.7 on (T4: tests by module).

kupiec_pof and christoffersen (v2.12.7: exact p-values). References do not reuse the combinatorics of the code:
- brute force: every one of the 2^n hit sequences (n <= 13), each with its Bernoulli(alpha) probability, the LR of
  each computed here from its transition counts; p_ind exact = the share of sequences with the same number of
  violations whose LR is at least the observed one, p_cc = the probability of the sequences whose LR_uc + LR_ind is at
  least the observed one, p_uc = the binomial mass, summed here in a loop, of the counts whose LR_uc is at least the
  observed one;
- the LR statistics themselves are those of v2.12.6, rewritten here from Christoffersen (1998);
- the chi2 p-values kept as *_chi2 equal scipy's chi2 survival function of those LRs.
realized_volatility and expected_shortfall_historical (v2.12.7, level D -> A): values written by hand.

Run from the repository root:  python3 tests/test_risk.py
"""
import itertools
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import risk  # noqa: E402

warnings.simplefilter("ignore")
results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def series_of(hits):
    """Returns and VaR whose violations are exactly `hits` (a return of -2 against a VaR of 1)."""
    h = np.asarray(hits, int)
    return pd.Series(np.where(h == 1, -2.0, 0.0)), pd.Series(np.ones(len(h)))


def ll(p, k):            # k * log(p) with 0 * log(0) = 0
    return k * math.log(p) if k else 0.0


def lr_uc_ref(n, x, a):
    pi = x / n
    return max(0.0, -2 * (ll(1 - a, n - x) + ll(a, x) - ll(1 - pi, n - x) - ll(pi, x)))


def lr_ind_ref(seq):
    c = {(i, j): 0 for i in (0, 1) for j in (0, 1)}
    for i, j in zip(seq[:-1], seq[1:]):
        c[(i, j)] += 1
    n00, n01, n10, n11 = c[(0, 0)], c[(0, 1)], c[(1, 0)], c[(1, 1)]
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    l1 = ll(1 - p01, n00) + ll(p01, n01) + ll(1 - p11, n10) + ll(p11, n11)
    l0 = ll(1 - pi, n00 + n10) + ll(pi, n01 + n11)
    return max(0.0, -2 * (l0 - l1))


def ge(v, obs):
    return v >= obs - 1e-9 * max(1.0, obs)


# ============================================================ 1. exact p-values against brute force
worst, n_cases = 0.0, 0
for n in (6, 9, 13):
    seqs = list(itertools.product((0, 1), repeat=n))
    for a in (0.05, 0.2, 0.5):
        lri = [lr_ind_ref(s) for s in seqs]
        xs = [sum(s) for s in seqs]
        lrc = [lr_uc_ref(n, x, a) + li for x, li in zip(xs, lri)]
        prob = [a ** x * (1 - a) ** (n - x) for x in xs]
        for i in range(0, len(seqs), max(1, len(seqs) // 60)):
            x = xs[i]
            r_, v_ = series_of(seqs[i])
            c = risk.christoffersen(r_, v_, a)
            same_x = [j for j in range(len(seqs)) if xs[j] == x]
            p_ind_bf = sum(ge(lri[j], lri[i]) for j in same_x) / len(same_x) if 0 < x < n else 1.0
            p_cc_bf = sum(p for p, v in zip(prob, lrc) if ge(v, lrc[i]))
            luc = lr_uc_ref(n, x, a)
            p_uc_bf = sum(math.comb(n, k) * a ** k * (1 - a) ** (n - k) for k in range(n + 1)
                          if ge(lr_uc_ref(n, k, a), luc))
            worst = max(worst, abs(c["p_ind"] - p_ind_bf), abs(c["p_cc"] - p_cc_bf), abs(c["p_uc"] - p_uc_bf),
                        abs(c["LR_ind"] - lri[i]), abs(c["LR_uc"] - luc))
            n_cases += 1
check(f"p_uc, p_ind and p_cc exact equal brute force over all 2^n sequences (n 6, 9, 13; alpha 0.05, 0.2, 0.5; "
      f"{n_cases} cases): largest difference {worst:.1e}", worst < 1e-12, worst)

# ============================================================ 2. a realistic case: n 250, alpha 1%, against brute force of the law
g = np.random.default_rng(2127)
for x_target in (1, 4, 9):
    h = np.zeros(250, int)
    h[g.choice(250, x_target, replace=False)] = 1
    r_, v_ = series_of(h)
    c = risk.christoffersen(r_, v_, 0.01)
    # p_ind by sampling placements of the x violations uniformly (the law under H0 given x), 200000 draws
    sims = np.zeros((200000, 250), bool)
    idx = np.argsort(g.random((200000, 250)), axis=1)[:, :x_target]
    np.put_along_axis(sims, idx, True, axis=1)
    a_, b_ = sims[:, :-1], sims[:, 1:]
    n11 = (a_ & b_).sum(1); n10 = (a_ & ~b_).sum(1); n01 = (~a_ & b_).sum(1); n00 = (~a_ & ~b_).sum(1)
    lrs = risk._lr_ind_counts(n00, n01, n10, n11)
    p_mc = float(np.mean(lrs >= c["LR_ind"] - 1e-9 * max(1, c["LR_ind"])))
    se = math.sqrt(max(p_mc * (1 - p_mc), 1e-6) / 200000)
    check(f"n 250, {x_target} violation(s): exact p_ind {c['p_ind']:.4f} within 4 Monte Carlo SEs of {p_mc:.4f} "
          "(uniform placements)", abs(c["p_ind"] - p_mc) < 4 * se + 1e-12, (c["p_ind"], p_mc, se))

# ============================================================ 3. chi2 keys, LR unchanged, Basel case of Kupiec
h = np.zeros(250, int); h[[10, 11, 100, 200, 201, 202]] = 1
r_, v_ = series_of(h)
c = risk.christoffersen(r_, v_, 0.01)
check("p_uc_chi2, p_ind_chi2, p_cc_chi2 are scipy's chi2 survival functions of LR_uc, LR_ind and LR_cc (1, 1, 2 df)",
      abs(c["p_uc_chi2"] - stats.chi2.sf(c["LR_uc"], 1)) < 1e-15 and abs(c["p_ind_chi2"] - stats.chi2.sf(c["LR_ind"], 1))
      < 1e-15 and abs(c["p_cc_chi2"] - stats.chi2.sf(c["LR_cc"], 2)) < 1e-15)
check("LR_uc and LR_ind as in Christoffersen (1998), rewritten here", abs(c["LR_uc"] - lr_uc_ref(250, 6, .01)) < 1e-12
      and abs(c["LR_ind"] - lr_ind_ref(list(h))) < 1e-12 and abs(c["LR_cc"] - c["LR_uc"] - c["LR_ind"]) < 1e-15)
check("P(viol | viol yesterday) = n11 / (n10 + n11) = 3/6", c["P(viol | viol yesterday)"] == 0.5)
# the size of the chi2 Kupiec in the Basel case, summed here over the binomial: 9.5% at 5%
size_chi2 = sum(stats.binom.pmf(k, 250, .01) for k in range(251) if stats.chi2.sf(lr_uc_ref(250, k, .01), 1) < .05)
size_ex = sum(stats.binom.pmf(k, 250, .01) for k in range(251)
              if risk.kupiec_pof(*series_of(np.r_[np.ones(k), np.zeros(250 - k)]), alpha=.01)["p_uc"] < .05)
check(f"Kupiec, 250 days at 99%: the chi2 test rejects {size_chi2:.2%} at 5% (the docstring's 9.5%), the exact one "
      f"{size_ex:.2%} (at most 5%)", round(100 * size_chi2, 1) == 9.5 and size_ex <= .05, (size_chi2, size_ex))

# ============================================================ 4. edges
for hh, lab in ((np.zeros(100, int), "no violation"), (np.ones(30, int), "a violation every day")):
    c0 = risk.christoffersen(*series_of(hh), alpha=.01)
    check(f"{lab}: p_ind 1 and a notice that independence cannot be tested; p_uc and p_cc finite",
          c0["p_ind"] == 1.0 and len(c0["warnings"]) == 1 and "cannot be tested" in c0["warnings"][0]["message"]
          and np.isfinite(c0["p_uc"]) and np.isfinite(c0["p_cc"]), c0["warnings"])
c1 = risk.christoffersen(*series_of(np.r_[np.zeros(99, int), 1]), alpha=.01)
check("one violation (on the last day): p_ind 1 (one violation cannot cluster), no notice",
      abs(c1["p_ind"] - 1.0) < 1e-12 and c1["warnings"] == [], c1)
c2 = risk.christoffersen(*series_of([0, 1]), alpha=.5)
check("n = 2: no exception, p in [0, 1]", all(0 <= c2[k_] <= 1 for k_ in ("p_uc", "p_ind", "p_cc")), c2)
# backtest_var uses the exact p-values and prints that they are exact
import contextlib  # noqa: E402
import io  # noqa: E402
rr = pd.Series(g.standard_t(5, 600) * 0.01)
vv = pd.Series(np.full(600, 0.025))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    tb = risk.backtest_var(rr, {"flat": vv}, alpha=0.01)
cc = risk.christoffersen(rr, vv, 0.01)
check("backtest_var reports the exact p_uc, p_ind and p_cc and says they are exact",
      all(abs(tb.loc["flat", k_] - cc[k_]) < 1e-15 for k_ in ("p_uc", "p_ind", "p_cc"))
      and "p_uc, p_ind and p_cc exact" in buf.getvalue(), buf.getvalue())

# ============================================================ 5. realized_volatility and expected_shortfall_historical
x = pd.Series([1.0, 2.0, 3.0, 5.0, 8.0])
rv = risk.realized_volatility(x, window=3)
check("realized_volatility, window 3 of 1, 2, 3, 5, 8: NaN, NaN, 1, sqrt(7/3), sqrt(19/3) (sample SD with its mean, ddof 1)",
      rv.iloc[:2].isna().all() and abs(rv.iloc[2] - 1.0) < 1e-15 and abs(rv.iloc[3] - math.sqrt(7 / 3)) < 1e-15
      and abs(rv.iloc[4] - math.sqrt(19 / 3)) < 1e-15, rv.tolist())
w = -np.arange(1.0, 101.0)                      # -1 .. -100
w = np.r_[g.permutation(w), 0.0]                # 100 values in random order, then a day to forecast
es = risk.expected_shortfall_historical(pd.Series(w), alpha=0.05, window=100)
# by hand: sorted ascending -100..-1; the 5% quantile by linear interpolation sits at position (100 - 1)*0.05 = 4.95,
# between -96 and -95: -95.05; returns at or below it are -100..-96 (5 values), mean -98: ES = 98, for the next day
check("expected_shortfall_historical, -1..-100 shuffled, alpha 5%, window 100: ES 98 on the day after the window "
      "(shift 1), NaN before", np.isnan(es.iloc[99]) and abs(es.iloc[100] - 98.0) < 1e-12, es.iloc[98:].tolist())
es1 = risk.expected_shortfall_historical(pd.Series(np.r_[g.permutation(-np.arange(1.0, 251.0)), 0.0]), alpha=0.01,
                                         window=250)
# position 249 * 0.01 = 2.49, between -248 and -247: returns at or below -247.51 are -250, -249, -248: ES 249
check("expected_shortfall_historical, -1..-250, alpha 1%, window 250: the mean of the 3 worst, 249 (the interpolated "
      "quantile decides how many enter)", abs(es1.iloc[250] - 249.0) < 1e-12, es1.iloc[250])

# ============================================================ 6. review r1 of v2.12.7
# S2-3: backtest_var with no violation says independence is not testable and prints the christoffersen notice
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    risk.backtest_var(pd.Series(np.zeros(250)), {"grande": pd.Series(np.ones(250))}, alpha=0.01)
out0 = buf.getvalue()
check("backtest_var, 250 days without a violation: 'independence and DQ not testable (no violation)', the notice "
      "printed, and never 'passes coverage, independence' (it said so in the first v2.12.7 head)",
      "independence and DQ not testable (no violation)" in out0 and "cannot be tested" in out0
      and "passes coverage, independence" not in out0, out0)
# S3-2: the tie tolerance is 1e-11 relative: two LRs 5e-10 apart are not a tie, two 1e-13 apart are
lr_ = np.array([10.0, 10.0 + 5e-9, 10.0 + 1e-12])
pr_ = np.array([0.5, 0.25, 0.25])
check("ties: TIE_REL is 1e-11; an LR 5e-10 relative above the observed one counts in its tail, one 5e-10 below does "
      "not, one 1e-13 relative below does", risk.TIE_REL == 1e-11
      and risk._tail(lr_, pr_, 10.0 + 5e-9) == 0.25 and risk._tail(lr_, pr_, 10.0 + 1e-12) == 1.0
      and risk._tail(np.array([10.0]), np.array([1.0]), 10.0 + 1e-12) == 1.0)

# ============================================================ 7. review r2 of v2.12.7
# S3-4: x = n, the warnings in attrs (also with show=False), p_dq NaN when the hits are constant
tn = risk.backtest_var(pd.Series(np.full(120, -2.0)), {"todo": pd.Series(np.ones(120))}, alpha=0.01, show=False)
t0_ = risk.backtest_var(pd.Series(np.zeros(250)), {"zero": pd.Series(np.ones(250))}, alpha=0.01, show=False)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    risk.backtest_var(pd.Series(np.full(120, -2.0)), {"todo": pd.Series(np.ones(120))}, alpha=0.01)
check("backtest_var, a violation every day: 'not testable (a violation every day)' printed; with show=False the notice "
      "is in attrs['warnings'] for each model; p_dq NaN for x = 0 and x = n (DQ is then a fixed number)",
      "not testable (a violation every day)" in buf.getvalue() and "no violation" not in buf.getvalue()
      and any("a violation every day" in w["message"] for w in tn.attrs.get("warnings", {}).get("todo", []))
      and any("no violation" in w["message"] for w in t0_.attrs.get("warnings", {}).get("zero", []))
      and np.isnan(tn.loc["todo", "p_dq"]) and np.isnan(t0_.loc["zero", "p_dq"]), (buf.getvalue(), tn.attrs))
# S3-5: a sequence and its time reversal give bit-identical LRs (the canonical order of n01 and n10), for any n
ok_tie, n_pairs = True, 0
for n_ in (1000, 30000, 50000):
    for x_ in (3, 57, 300, 1100):
        if x_ >= n_:
            continue
        for R_ in sorted({1, max(1, x_ // 3), x_ // 2 or 1, x_ - 1 or 1}):
            n11 = x_ - R_
            v10 = float(risk._lr_ind_counts(n_ - 1 - (x_ - 1 - n11) - (x_ - n11) - n11, x_ - 1 - n11, x_ - n11, n11))
            v01 = float(risk._lr_ind_counts(n_ - 1 - (x_ - n11) - (x_ - 1 - n11) - n11, x_ - n11, x_ - 1 - n11, n11))
            ok_tie = ok_tie and v10 == v01
            n_pairs += 1
check(f"the LR of a sequence and of its time reversal (first and last day swapped, same runs) is the same float for n "
      f"up to 50000 ({n_pairs} pairs; rounding separated such ties near n 30000 before the canonical order)", ok_tie)

# ============================================================ 8. review r3 of v2.12.7
# S3-3: the DQ test uses the hits after its first 4 days; when those are constant p_dq is NaN (before: 0.870 and
# "passes DQ" with violations only in days 1 to 4; 0.0 and "predictable" with the only day without one at the start)
r_e, r_l = np.zeros(250), np.full(250, -3.0)
r_e[:4] = -3.0
r_l[0] = 0.0
buf3 = io.StringIO()
with contextlib.redirect_stdout(buf3):
    te = risk.backtest_var(pd.Series(r_e), {"early": pd.Series(np.full(250, 2.0))}, alpha=0.01)
tl = risk.backtest_var(pd.Series(r_l), {"late": pd.Series(np.full(250, 2.0))}, alpha=0.01, show=False)
check("backtest_var: violations only in the first 4 days, or the only day without one there: p_dq NaN, 'DQ not "
      "testable' printed (not 'passes ... DQ' nor 'predictable'), a NOTICE in attrs with show=False",
      np.isnan(te.loc["early", "p_dq"]) and np.isnan(tl.loc["late", "p_dq"])
      and "DQ not testable" in buf3.getvalue() and "and DQ at 5%" not in buf3.getvalue()
      and "predictable" not in buf3.getvalue()
      and any("no violation after the first 4 days" in w["message"] for w in te.attrs["warnings"]["early"])
      and any("a violation every day after the first 4 days" in w["message"] for w in tl.attrs["warnings"]["late"])
      and te.loc["early", "violations"] == 4, (buf3.getvalue(), tl.attrs))
# the DQ still runs when one violation falls after day 4 (the NaN is not too wide)
r_m = np.zeros(250)
r_m[[1, 120]] = -3.0
tm = risk.backtest_var(pd.Series(r_m), {"m": pd.Series(np.full(250, 2.0))}, alpha=0.01, show=False)
check("backtest_var: with a violation after the first 4 days p_dq is a number (the DQ of dq_test)",
      np.isfinite(tm.loc["m", "p_dq"]) and abs(tm.loc["m", "p_dq"] - risk.dq_test(pd.Series(r_m),
      pd.Series(np.full(250, 2.0)), 0.01)["p_dq"]) < 1e-12, tm.loc["m", "p_dq"])

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
