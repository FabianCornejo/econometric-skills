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

# =====================================================================================================================
# v2.12.14: var_garch (the fitted distribution's quantile, several starts, convergence read) and dq_test (simulated
# null law, rank as df). References written here: Hansen's skewed-t density and the GED (scipy's gennorm) integrated
# numerically; the rolling loop of v2.12.13 rewritten from arch's fit, fix and forecast; the DQ quadratic form by
# least squares; fits replaced by fixed fakes where a check must not depend on where arch's optimiser stops.
# =====================================================================================================================
import contextlib  # noqa: E402
import io  # noqa: E402

from arch import arch_model  # noqa: E402
from scipy import integrate, optimize, special  # noqa: E402

import volatility as vol  # noqa: E402


def hansen_pdf(z, eta, lam):
    c = math.gamma((eta + 1) / 2) / (math.sqrt(math.pi * (eta - 2)) * math.gamma(eta / 2))
    a = 4 * lam * c * (eta - 2) / (eta - 1)
    b = math.sqrt(1 + 3 * lam ** 2 - a ** 2)
    side = (1 - lam) if z < -a / b else (1 + lam)
    return b * c * (1 + ((b * z + a) / side) ** 2 / (eta - 2)) ** (-(eta + 1) / 2)


def q_es_numeric(pdf, alpha, lo=-60.0):
    """alpha-quantile and E[Z | Z <= q] of a density, by quadrature and root finding."""
    cdf = lambda x: integrate.quad(pdf, lo, x, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    q = optimize.brentq(lambda x: cdf(x) - alpha, -30.0, 0.0, xtol=1e-13, rtol=1e-13)
    es = integrate.quad(lambda x: x * pdf(x), lo, q, epsabs=1e-13, epsrel=1e-12, limit=400)[0] / alpha
    return q, es


def raises_value(f, *a, **k):
    try:
        f(*a, **k)
        return ""
    except ValueError as e_:
        return str(e_)
    except Exception as e_:  # noqa: BLE001
        return f"other: {type(e_).__name__}"


# --- names
def name_of(d):
    try:
        return vol._dist_name(d)
    except Exception as e_:  # noqa: BLE001 (a name that should pass and raises is a FAIL, not a crash)
        return f"{type(e_).__name__}"


check("_dist_name maps arch's names and their case to the skill's four ('StudentsT' -> 't', 'SkewStudent' -> 'skewt', "
      "'Gaussian' -> 'normal', 'Generalized Error' -> 'ged') and each name to itself",
      [name_of(d) for d in ("StudentsT", "T", "t", "SkewStudent", "SKEWT", "Gaussian", "normal",
                                   "Generalized Error", "ged", " t ")]
      == ["t", "t", "t", "skewt", "skewt", "normal", "normal", "ged", "ged", "t"])
try:
    vol._dist_name("laplace")
    _dn = ""
except ValueError as e_:
    _dn = str(e_)
check("_dist_name refuses a name arch does not have, with the names it takes", "laplace" in _dn and "skewt" in _dn
      and "studentst" in _dn, _dn)

# --- the quantile and the ES factor of the fitted distribution, against densities integrated here
for a_ in (0.01, 0.025, 0.05):
    qn, en = risk._fitted_q_es("normal", a_, pd.Series(dtype=float))
    check(f"_fitted_q_es normal at {a_}: the normal quantile and -pdf/alpha",
          abs(qn - stats.norm.ppf(a_)) < 1e-14 and abs(en + stats.norm.pdf(stats.norm.ppf(a_)) / a_) < 1e-14)
    for nu_ in (4.0, 9.5):
        qt, et = risk._fitted_q_es("t", a_, pd.Series({"nu": nu_}))
        sc_ = math.sqrt((nu_ - 2) / nu_)
        qr, er = q_es_numeric(lambda x: stats.t.pdf(x / sc_, nu_) / sc_, a_, lo=-2000.0)
        check(f"_fitted_q_es t({nu_}) at {a_}: quantile and ES of the unit-variance t integrated here",
              abs(qt - qr) < 1e-8 and abs(et - er) < 1e-6, (qt, qr, et, er))
    for eta_, lam_ in ((5.0, -0.5), (12.0, 0.3), (4.2, -0.9)):
        qs, es_ = risk._fitted_q_es("skewt", a_, pd.Series({"eta": eta_, "lambda": lam_}))
        qr, er = q_es_numeric(lambda x: hansen_pdf(x, eta_, lam_), a_, lo=-3000.0)
        check(f"_fitted_q_es skewt(eta {eta_}, lambda {lam_}) at {a_}: Hansen's density integrated here",
              abs(qs - qr) < 1e-7 and abs(es_ - er) < 1e-5, (qs, qr, es_, er))
    for nu_ in (1.2, 2.0, 1.7):
        qg, eg = risk._fitted_q_es("ged", a_, pd.Series({"nu": nu_}))
        gsc = math.sqrt(special.gamma(1 / nu_) / special.gamma(3 / nu_))
        qr, er = q_es_numeric(lambda x: stats.gennorm.pdf(x, nu_, scale=gsc), a_, lo=-80.0)
        check(f"_fitted_q_es ged({nu_}) at {a_}: scipy's gennorm with unit variance integrated here",
              abs(qg - qr) < 1e-7 and abs(eg - er) < 1e-5, (qg, qr, eg, er))
qg2, _ = risk._fitted_q_es("ged", 0.01, pd.Series({"nu": 2.0}))
check("the GED with nu = 2 is the normal: same 1% quantile", abs(qg2 - stats.norm.ppf(0.01)) < 1e-9, qg2)


# --- data
def garch_sim(seed, n, innov, a=0.08, b=0.87, burn=500):
    rng_ = np.random.default_rng(seed)
    z = innov(rng_, n + burn)
    s2, e = 1.44, np.empty(n + burn)
    for t_ in range(n + burn):
        if t_:
            s2 = 1.44 * (1 - a - b) + a * e[t_ - 1] ** 2 + b * s2
        e[t_] = math.sqrt(s2) * z[t_]
    return pd.Series(0.05 + e[burn:])


t6 = lambda g, n: g.standard_t(6, n) * math.sqrt(4 / 6)
x14 = garch_sim(2121401, 1260, t6)


def loop_v21213(r, alpha, window, refit_every, dist="t", o=0):
    """The rolling loop of v2.12.13 for t errors, rewritten: arch's default start only, fix + forecast every day, the
    closed-form t quantile."""
    out = np.full((len(r), 3), np.nan)
    par = None
    for t_ in range(window, len(r)):
        if par is None or (t_ - window) % refit_every == 0:
            par = arch_model(r.iloc[t_ - window:t_], mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist).fit(
                disp="off", show_warning=False).params
        fr = arch_model(r.iloc[t_ - window:t_], mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist).fix(
            par).forecast(horizon=1, reindex=False)
        mu_, s_ = float(fr.mean.iloc[0, 0]), math.sqrt(float(fr.variance.iloc[0, 0]))
        nu_ = float(par["nu"])
        qz = stats.t.ppf(alpha, nu_) * math.sqrt((nu_ - 2) / nu_)
        tq = stats.t.ppf(alpha, nu_)
        ez = -(stats.t.pdf(tq, nu_) / alpha) * (nu_ + tq ** 2) / (nu_ - 1) * math.sqrt((nu_ - 2) / nu_)
        out[t_] = [-(mu_ + s_ * qz), -(mu_ + s_ * ez), s_]
    return out


buf14 = io.StringIO()
with contextlib.redirect_stdout(buf14):
    g14 = risk.var_garch(x14, 0.01, window=1000, refit_every=65)
ref14 = loop_v21213(x14, 0.01, 1000, 65)
u14 = g14.attrs["used"]
check("var_garch (window 1000, t errors, a series where no start beats arch's default): VaR, ES and sigma equal the "
      "one-start loop of v2.12.13 rewritten here; nothing is printed and there is no finding",
      u14["n_start_switched"] == 0 and np.allclose(g14[["VaR", "ES", "sigma"]].to_numpy()[1000:], ref14[1000:],
                                                    rtol=1e-10, atol=0)
      and g14["VaR"].iloc[:1000].isna().all() and g14.attrs["warnings"] == [] and buf14.getvalue() == "",
      (u14, buf14.getvalue()))
check("var_garch attrs['used'] records the call and the refits (4 refits of 5 starts, none failed, the scale 1, the "
      "skill's name of the distribution, the last parameters, the version)",
      u14["n_refits"] == 4 and u14["starts_per_refit"] == 5 and u14["n_not_converged"] == 0
      and u14["not_converged_at"] == [] and u14["scales"] == [1.0] and u14["dist"] == "t" and u14["window"] == 1000
      and u14["refit_every"] == 65 and u14["alpha"] == 0.01 and u14["max_start_gap"] == 0.0
      and set(u14["last_params"]) == {"mu", "omega", "alpha[1]", "beta[1]", "nu"}
      and u14["skill_version"] == __import__("reporting").SKILL_VERSION, u14)
g14b = risk.var_garch(x14, 0.01, window=1000, refit_every=65, dist="StudentsT", show=False)
g14c = risk.var_garch(x14, 0.01, window=1000, refit_every=65, dist="T", show=False)
gn14 = risk.var_garch(x14, 0.01, window=1000, refit_every=65, dist="normal", show=False)
check("var_garch: dist 'StudentsT' and 'T' give the numbers of 't' (in v2.12.13 they got the normal quantile: a VaR "
      "12% lower with t(4) data), and they differ from dist='normal'",
      g14b.equals(g14) and g14c.equals(g14) and g14b.attrs["used"]["dist"] == "t"
      and (g14["VaR"].iloc[1000:] > 1.02 * gn14["VaR"].iloc[1000:]).all(),
      (g14b["VaR"].iloc[1000], g14["VaR"].iloc[1000], gn14["VaR"].iloc[1000]))

# skewed t and GED: the VaR is mu + sigma times the quantile of the FITTED distribution, integrated here
skw = lambda g, n: np.asarray(__import__("arch").univariate.distribution.SkewStudent().ppf(g.random(n), [5.0, -0.5]))
xs14 = garch_sim(2121402, 4000, skw)
gs14 = risk.var_garch(xs14, 0.01, window=1000, refit_every=250, dist="skewt", show=False)
lp = gs14.attrs["used"]["last_params"]
qr, er = q_es_numeric(lambda x: hansen_pdf(x, lp["eta"], lp["lambda"]), 0.01, lo=-3000.0)
last = gs14.iloc[-1]
check("var_garch dist='skewt': on the last day (VaR - (-mu)) / sigma is minus the 1% quantile of Hansen's density at "
      "the fitted eta and lambda, integrated here, and the ES its tail mean; the column nu is NaN",
      abs((last["VaR"] + lp["mu"]) / last["sigma"] + qr) < 1e-6 and abs((last["ES"] + lp["mu"]) / last["sigma"] + er) < 1e-4
      and qr < stats.norm.ppf(0.01) - 0.3 and gs14["nu"].isna().all(), (last.to_dict(), lp, qr, er))
viol_s = int((xs14.iloc[1000:] < -gs14["VaR"].iloc[1000:]).sum())
check("var_garch dist='skewt' on GARCH data with skewed-t(5, -0.5) errors, 3,000 days at 1%: 14 to 46 violations "
      "(30 expected, a band of 3 binomial SDs fixed before the run; the normal quantile of v2.12.13 gave 2.65 times "
      "the expected number on such data)", 14 <= viol_s <= 46, viol_s)
ged_i = lambda g, n: stats.gennorm.rvs(1.2, scale=math.sqrt(special.gamma(1 / 1.2) / special.gamma(3 / 1.2)), size=n,
                                       random_state=g)
xg14 = garch_sim(2121403, 1100, ged_i)
gg14 = risk.var_garch(xg14, 0.01, window=1000, refit_every=100, dist="ged", show=False)
lpg = gg14.attrs["used"]["last_params"]
gsc = math.sqrt(special.gamma(1 / lpg["nu"]) / special.gamma(3 / lpg["nu"]))
qr, er = q_es_numeric(lambda x: stats.gennorm.pdf(x, lpg["nu"], scale=gsc), 0.01, lo=-80.0)
lastg = gg14.iloc[-1]
check("var_garch dist='ged': VaR and ES from the fitted GED's quantile and tail mean (gennorm integrated here); the "
      "column nu is the fitted nu",
      abs((lastg["VaR"] + lpg["mu"]) / lastg["sigma"] + qr) < 1e-6
      and abs((lastg["ES"] + lpg["mu"]) / lastg["sigma"] + er) < 1e-4 and abs(lastg["nu"] - lpg["nu"]) < 1e-12,
      (lastg.to_dict(), lpg, qr, er))


# --- the starts of each refit: what var_garch hands to _multi_start_fit, recorded
class FakeFit:
    def __init__(self, params, flag=0, llf=-1000.0):
        self.params, self.convergence_flag, self.loglikelihood = params, flag, llf


_orig_msf = vol._multi_start_fit
calls = []


def recorder(am, kind, x, nested=None, nested_alt=None, extra=()):
    res, info = _orig_msf(am, kind, x, nested=nested, nested_alt=nested_alt, extra=extra)
    calls.append({"kind": kind, "nested": nested, "extra": [np.asarray(e, float) for e in extra], "res": res,
                  "tried": info["tried"], "sd": float(np.std(np.asarray(x, float), ddof=1)), "n": len(x)})
    return res, info


vol._multi_start_fit = recorder
try:
    gr14 = risk.var_garch(x14 / 100, 0.01, window=1000, refit_every=130, o=1, show=False)
finally:
    vol._multi_start_fit = _orig_msf
check("var_garch (o=1, returns in decimals): each refit goes to _multi_start_fit as a 'gjr' on the window in unit scale "
      "(SD in [1, 10)), with the converged constant-variance fit of that window as nested (sigma2 among its parameters)",
      len(calls) == 2 and all(c_["kind"] == "gjr" and 1 <= c_["sd"] < 10 and c_["nested"] is not None
                              and "sigma2" in c_["nested"].params.index and "gamma[1]" in c_["res"].params.index
                              for c_ in calls), [(c_["kind"], c_["sd"]) for c_ in calls])
check("var_garch: the first refit has no start from a previous refit; the second has one, the parameters kept at the "
      "first (same scale), and so tries one more start (5, then 6 with the gamma of the GJR)",
      len(calls[0]["extra"]) == 0 and len(calls[1]["extra"]) == 1
      and np.array_equal(calls[1]["extra"][0], calls[0]["res"].params.to_numpy(float))
      and calls[1]["tried"] == calls[0]["tried"] + 1, (calls[0]["tried"], calls[1]["tried"]))
check("_rescaled_start: parameters fitted to c0·r written for c1·r: mu times the ratio, omega times its square, the "
      "rest unchanged",
      np.allclose(risk._rescaled_start(pd.Series({"mu": 0.2, "omega": 0.5, "alpha[1]": 0.1, "beta[1]": 0.8, "nu": 6.0}),
                                       10.0), [2.0, 50.0, 0.1, 0.8, 6.0], rtol=1e-15)
      and np.allclose(risk._rescaled_start(pd.Series({"Const": 0.2, "omega": 0.5, "gamma[1]": 0.3}), 0.1),
                      [0.02, 0.005, 0.3], rtol=1e-15))

# _multi_start_fit's extra starts, with fakes: an extra start that is more than 0.05 higher is kept; within 0.05 the
# default stays
class FakeModel:
    def __init__(self, llfs):
        self.llfs, self.svs = list(llfs), []

    def fit(self, disp="off", show_warning=False, starting_values=None):
        self.svs.append(None if starting_values is None else np.asarray(starting_values, float))
        p0 = pd.Series({"mu": 0.0, "omega": 0.1, "alpha[1]": 0.1, "beta[1]": 0.8, "nu": 8.0})
        if starting_values is not None:
            p0 = pd.Series(np.asarray(starting_values, float), index=p0.index)
        return FakeFit(p0, 0, self.llfs[len(self.svs) - 1])


ex = np.array([0.3, 0.2, 0.07, 0.9, 5.0])
fm = FakeModel([-100.0, -100.0, -100.0, -99.9])
rk, ik = vol._multi_start_fit(fm, "garch", np.ones(50), extra=[ex])
fm2 = FakeModel([-100.0, -100.0, -100.0, -99.96])
rk2, ik2 = vol._multi_start_fit(fm2, "garch", np.ones(50), extra=[ex])
fm3 = FakeModel([-100.0, -100.0, -100.0])
try:
    rk3, ik3 = vol._multi_start_fit(fm3, "garch", np.ones(50), extra=[np.array([1.0, np.nan, 0.1, 0.8, 5.0]), np.ones(3)])
except Exception as e_:  # noqa: BLE001
    ik3 = {"tried": f"{type(e_).__name__}"}
check("_multi_start_fit(extra=...): an extra start is tried after the others, at the vector given; 0.1 above the "
      "default it is kept (chosen 2, gap 0.1), 0.04 above it is not (the 0.05 rule); a vector with NaN or of another "
      "length is skipped",
      ik["tried"] == 4 and np.array_equal(fm.svs[3], ex) and ik["chosen"] == 2 and abs(ik["gap"] - 0.1) < 1e-12
      and np.array_equal(rk.params.to_numpy(), ex) and ik2["chosen"] == -1 and ik2["gap"] == 0.0
      and ik3["tried"] == 3 and len(fm3.svs) == 3, (ik, ik2, ik3))


# --- what var_garch does with the fit it gets back: fakes in place of _multi_start_fit
p_a = pd.Series({"mu": 0.05, "omega": 0.06, "alpha[1]": 0.08, "beta[1]": 0.87, "nu": 6.0})
p_b = pd.Series({"mu": 0.02, "omega": 0.30, "alpha[1]": 0.20, "beta[1]": 0.50, "nu": 9.0})
seq = [(p_a, 0, -1, 0.0), (p_b, 0, 4, 0.31), (p_a, 1, -1, 0.0), (p_a, 0, -1, 0.0)]
got_extra = []


def fake_msf(am, kind, x, nested=None, nested_alt=None, extra=()):
    par, flag, chosen, gap = seq[min(len(got_extra), len(seq) - 1)]
    got_extra.append([np.asarray(e, float) for e in extra])
    return FakeFit(par, flag), {"tried": 5 + len(extra), "chosen": chosen, "gap": gap}


vol._multi_start_fit = fake_msf
buf_f = io.StringIO()
try:
    with contextlib.redirect_stdout(buf_f):
        gf = risk.var_garch(x14.iloc[:1080], 0.01, window=1000, refit_every=20)
finally:
    vol._multi_start_fit = _orig_msf


def var_fixed(r, t_, par, alpha=0.01, window=1000):
    fr = arch_model(r.iloc[t_ - window:t_], mean="Constant", vol="GARCH", p=1, o=0, q=1, dist="t").fix(par).forecast(
        horizon=1, reindex=False)
    nu_ = float(par["nu"])
    return -(float(fr.mean.iloc[0, 0]) + math.sqrt(float(fr.variance.iloc[0, 0])) * stats.t.ppf(alpha, nu_)
             * math.sqrt((nu_ - 2) / nu_))


check("var_garch uses the fit _multi_start_fit returns: with the parameters of a fake fit in each block, the VaR of "
      "days 1000, 1019, 1020, 1039 and 1060 is the fixed-parameter forecast computed here with that block's parameters",
      all(abs(gf["VaR"].iloc[t_] - var_fixed(x14, t_, par)) < 1e-10
          for t_, par in ((1000, p_a), (1019, p_a), (1020, p_b), (1039, p_b), (1060, p_a), (1079, p_a))),
      gf["VaR"].iloc[[1000, 1020, 1060]].tolist())
check("a refit whose kept fit did not converge gives no number: VaR, ES and sigma are NaN on its 20 days and only "
      "there, and the next block has numbers again",
      gf[["VaR", "ES", "sigma"]].iloc[1040:1060].isna().all().all()
      and gf[["VaR", "ES", "sigma"]].iloc[1000:1040].notna().all().all()
      and gf[["VaR", "ES", "sigma"]].iloc[1060:1080].notna().all().all(), gf.iloc[1038:1062])
wf = gf.attrs["warnings"]
uf = gf.attrs["used"]
check("that refit is a WARNING with the count, the date and the days without a VaR, and an action; attrs['used'] has "
      "the count and the place",
      [w["level"] for w in wf] == ["warning", "notice"]
      and "1 of the 4 refits did not converge (the first at 1040)" in wf[0]["message"] and "(20 days)" in wf[0]["message"]
      and "NaN from each of them to the next refit" in wf[0]["message"] and "say how many days have no VaR" in wf[0]["action"]
      and "drop scale=" not in wf[0]["action"] and uf["n_not_converged"] == 1 and uf["not_converged_at"] == [1040]
      and uf["n_refits"] == 4, wf)
check("a refit where another start replaced arch's default is a NOTICE with the count and the largest gap; "
      "attrs['used'] counts it",
      "in 1 of the 4 refits arch's default start stopped below another start (by up to 0.31 in the log-likelihood)"
      in wf[1]["message"] and uf["n_start_switched"] == 1 and abs(uf["max_start_gap"] - 0.31) < 1e-12, wf[1])
check("the start from the previous refit is the last CONVERGED fit kept: none at the first refit, the first block's "
      "parameters at the second, the second's at the third and, after the refit that failed, still the second's",
      [len(e) for e in got_extra] == [0, 1, 1, 1] and np.array_equal(got_extra[1][0], p_a.to_numpy())
      and np.array_equal(got_extra[2][0], p_b.to_numpy()) and np.array_equal(got_extra[3][0], p_b.to_numpy()), got_extra)
out_f = buf_f.getvalue()
got_extra.clear()
vol._multi_start_fit = fake_msf
buf_q = io.StringIO()
import _quiet  # noqa: E402  (v2.12.28: with show=False a returned warning is printed, each text once in a process)
_quiet._SHOWN.clear()
_quiet._CAPPED.clear()
try:
    with contextlib.redirect_stdout(buf_q):
        gq = risk.var_garch(x14.iloc[:1080], 0.01, window=1000, refit_every=20, show=False)
finally:
    vol._multi_start_fit = _orig_msf
def _lines_of_quiet(func, ws):
    """What a call with show=False prints for these findings since v2.12.28 (scripts/_quiet.py), written from the
    findings: the line of the call, then level and message, and the action, of each."""
    return (f"  {func} (show=False) returned {len(ws)} warning{'s' if len(ws) != 1 else ''}:\n"
            + "".join(f"    {w['level'].upper()}: {w['message']}\n      action: {w['action']}\n" for w in ws))


check("show=False prints the line of the call and the two findings, with level and action, and nothing else "
      "(v2.12.28; nothing until v2.12.27), with the same findings in attrs['warnings']",
      buf_q.getvalue() == _lines_of_quiet("risk.var_garch", gq.attrs["warnings"])
      and [w["level"] for w in gq.attrs["warnings"]] == ["warning", "notice"], buf_q.getvalue())
# the start from the previous refit when the scale changes between two refits: a window with SD just above 1 (scale
# 1), and the next, where 20 returns at the mean replace 20 of the old ones, with SD just below 1 (scale 10)
zc = np.random.default_rng(2121405).standard_t(8, 1000)
zc = zc - zc.mean()
s_1, s_2 = zc.std(ddof=1), np.r_[zc[20:], np.zeros(20)].std(ddof=1)
x_sc = pd.Series(np.r_[zc, np.zeros(40)] / math.sqrt(s_1 * s_2))      # SD just above 1, then just below
calls.clear()
vol._multi_start_fit = recorder
try:
    g_sc = risk.var_garch(x_sc, 0.01, window=1000, refit_every=20, show=False)
finally:
    vol._multi_start_fit = _orig_msf
if len(calls) == 2 and len(calls[1]["extra"]) == 1:
    p1 = calls[0]["res"].params.astype(float)
    exp_sc = p1.copy()
    exp_sc["mu"], exp_sc["omega"] = 10 * p1["mu"], 100 * p1["omega"]
    sc_ok = (np.allclose(calls[1]["extra"][0], exp_sc.to_numpy(), rtol=1e-12, atol=0)
             and s_2 < s_1 and 1.0 < calls[0]["sd"] < 1.1 and 9.0 < calls[1]["sd"] < 10.0
             and g_sc.attrs["used"]["scales"] == [1.0, 10.0])
else:
    sc_ok = False
check("when the scale goes from 1 to 10 between two refits (window SD just above 1, then just below), the start from the "
      "previous refit is its parameters in the new unit: mu times 10, omega times 100, the rest unchanged",
      sc_ok, [(c_["sd"], len(c_["extra"])) for c_ in calls])
check("show=True prints the findings with level and action (what show=False prints is checked above)",
      out_f.startswith("var_garch:") and out_f.count("WARNING: 1 of the 4 refits did not converge") == 1
      and out_f.count("NOTICE: in 1 of the 4 refits") == 1 and out_f.lower().count("action:") == 2, out_f)

# end to end: arch stopped at one iteration in every start is a real fit that did not converge
import arch.univariate.base as _ab  # noqa: E402

_orig_fit = _ab.ARCHModel.fit
_ab.ARCHModel.fit = lambda self, *a, **k: _orig_fit(self, *a, **{**k, "options": {"maxiter": 1}})
buf_m = io.StringIO()
try:
    with contextlib.redirect_stdout(buf_m):
        gm = risk.var_garch(x14.iloc[:1040], 0.01, window=1000, refit_every=20)
finally:
    _ab.ARCHModel.fit = _orig_fit
check("with arch stopped after one iteration in every start (a real fit that did not converge), every block is NaN "
      "and the WARNING counts 2 of 2 refits and 40 days",
      gm[["VaR", "ES", "sigma"]].iloc[1000:].isna().all().all() and gm.attrs["used"]["n_not_converged"] == 2
      and "2 of the 2 refits did not converge" in gm.attrs["warnings"][0]["message"]
      and "(40 days)" in gm.attrs["warnings"][0]["message"] and gm.attrs["used"]["last_params"] is None,
      (gm.attrs["warnings"], buf_m.getvalue()))

# an explicit scale (review r1, S2-1): nothing from SD 0.8 to 30, a NOTICE from 0.1 to 0.8 and from 30 to 100, the
# WARNING below 0.1 and from 100 on; one window with the SD of scale·r set on each side of each limit (fake fits)
zs = x14.iloc[:1000].to_numpy()
zs = (zs - zs.mean()) / zs.std(ddof=1)
lev, txt_sc = {}, {}
for sd_ in (0.0995, 0.1005, 0.795, 0.805, 29.9, 30.1, 99.5, 100.5):
    got_extra.clear()
    vol._multi_start_fit = fake_msf
    try:
        g_ = risk.var_garch(pd.Series(np.r_[zs * sd_ / 7.0, np.zeros(5)]), 0.01, window=1000, refit_every=20, scale=7.0,
                            show=False)
    finally:
        vol._multi_start_fit = _orig_msf
    lev[sd_] = [w["level"] for w in g_.attrs["warnings"] if "scale=7 leaves the SD" in w["message"]]
    txt_sc[sd_] = " | ".join(w["message"] for w in g_.attrs["warnings"] if "scale=7 leaves the SD" in w["message"])
check("an explicit scale: the SD of scale·r below 0.1 or at 100 or more is a WARNING, from 0.1 to 0.8 and from 30 to "
      "100 a NOTICE, from 0.8 to 30 nothing (one case on each side of each of the four limits)",
      lev == {0.0995: ["warning"], 0.1005: ["notice"], 0.795: ["notice"], 0.805: [], 29.9: [], 30.1: ["notice"],
              99.5: ["notice"], 100.5: ["warning"]}, lev)
check("the scale findings count the windows (1 of the 1) and each side of the WARNING has its own measured text: below "
      "0.1 the default start that does not converge (8% to 40%), from 100 on a fit that converges at another optimum "
      "(review r2: none of 720 refits failed, VaR off on 4% to 58% of days)",
      all("in 1 of the 1 refit windows" in txt_sc[k_] for k_ in (0.0995, 0.1005, 0.795, 30.1, 99.5, 100.5))
      and "below 0.1 in 1 of" in txt_sc[0.0995] and "8% to 40%" in txt_sc[0.0995] and "at 100 or more" not in txt_sc[0.0995]
      and "at 100 or more in 1 of" in txt_sc[100.5] and "another optimum without failing" in txt_sc[100.5]
      and "none of 720 refits" in txt_sc[100.5] and "4% to 58% of days" in txt_sc[100.5] and "8% to 40%" not in txt_sc[100.5]
      and "between 0.1 and 0.8 or between 30 and 100" in txt_sc[0.795], txt_sc)
check("scale must be a positive number: -1 (which gave a negative VaR), 0 and inf are refused",
      all("scale must be a positive number" in raises_value(risk.var_garch, x14.iloc[:1010], 0.01, scale=v_, show=False)
          for v_ in (-1.0, 0.0, float("inf"))))
buf_s = io.StringIO()
with contextlib.redirect_stdout(buf_s):
    gsc14 = risk.var_garch(x14.iloc[:1040] / 100, 0.01, window=1000, refit_every=20, scale=1.0)
ws = [w for w in gsc14.attrs["warnings"] if "leaves the SD" in w["message"]]
x08 = x14.iloc[:1040] / x14.iloc[:1000].std(ddof=1) * 0.009
g_ok = risk.var_garch(x08, 0.01, window=1000, refit_every=20, scale=100.0, show=False)
g_no = risk.var_garch(x08, 0.01, window=1000, refit_every=20, show=False)
check("scale=1 on returns in decimals (real fits): the WARNING says the SD is below 0.1 in 2 of the 2 refit windows, "
      "with the measured 8% to 40%, and to use scale=None; scale=100 on returns with a daily SD of 0.9% (the default of "
      "v2.12.3 and earlier, SD 0.9 for arch) has no finding about the scale and the VaR of the default scale within 1%",
      len(ws) == 1 and ws[0]["level"] == "warning" and "scale=1 leaves the SD of the returns below 0.1 "
      "in 2 of the 2 refit windows" in ws[0]["message"] and "8% to 40%" in ws[0]["message"]
      and "scale=None" in ws[0]["action"] and "__" not in ws[0]["message"]
      and not any("leaves the SD" in w["message"] for w in g_ok.attrs["warnings"])
      and np.allclose(g_ok["VaR"].iloc[1000:], g_no["VaR"].iloc[1000:], rtol=0.01, atol=0), (ws, g_ok.attrs["warnings"]))

# review r1, S2-2: two refits where another start won (gaps 0.12 and 0.31), a refit that did not converge, a fit flagged
# converged with a NaN parameter, a default start that failed and was replaced, and a short last block (7 days)
p_nan = p_a.copy()
p_nan["omega"] = np.nan
seq2 = [(p_a, 0, 4, 0.12), (p_b, 0, 2, 0.31), (p_nan, 0, -1, 0.0), (p_a, 0, 3, 0.0, True), (p_a, 1, -1, 0.0)]
n_seq2 = []


def fake_msf2(am, kind, x, nested=None, nested_alt=None, extra=()):
    e = seq2[min(len(n_seq2), len(seq2) - 1)]
    n_seq2.append(1)
    return FakeFit(e[0], e[1]), {"tried": 5, "chosen": e[2], "gap": e[3], "default_failed": len(e) > 4}


vol._multi_start_fit = fake_msf2
try:
    g2 = risk.var_garch(x14.iloc[:1087], 0.01, window=1000, refit_every=20, show=False)
except Exception as e_:  # noqa: BLE001 (arch refuses NaN parameters: reaching it is a FAIL below, not a crash)
    g2 = pd.DataFrame({"VaR": np.zeros(1087)})
    g2.attrs.update(warnings=[{"message": f"{type(e_).__name__}"}], used={
        "n_not_converged": -1, "not_converged_at": [], "n_start_switched": -1, "max_start_gap": -1.0, "n_default_failed": -1})
finally:
    vol._multi_start_fit = _orig_msf
w2, u2 = g2.attrs["warnings"], g2.attrs["used"]
m2 = " | ".join(w["message"] for w in w2)
check("with two refits that did not give a fit (a fit flagged converged with a NaN parameter at 1040, one not converged "
      "at 1080 in a last block of 7 days): the WARNING counts 2 of the 5 refits, names the first (1040) and 27 days, "
      "and those 27 days and only they are NaN",
      "2 of the 5 refits did not converge (the first at 1040)" in m2 and "(27 days)" in m2
      and u2["n_not_converged"] == 2 and u2["not_converged_at"] == [1040, 1080]
      and int(g2["VaR"].iloc[1000:].isna().sum()) == 27 and g2["VaR"].iloc[1040:1060].isna().all()
      and g2["VaR"].iloc[1080:].isna().all() and g2["VaR"].iloc[1060:1080].notna().all(), (m2, u2))
check("two refits where another start won with gaps 0.12 and 0.31: the NOTICE says 2 of the 5 and the largest gap, "
      "0.31; the refit whose default start did not converge is counted apart (review r1, S3-4), in its own NOTICE, and "
      "not as a default that stopped below",
      "in 2 of the 5 refits arch's default start stopped below another start (by up to 0.31 in the log-likelihood)" in m2
      and u2["n_start_switched"] == 2 and abs(u2["max_start_gap"] - 0.31) < 1e-12 and u2["n_default_failed"] == 1
      and "in 1 of the 5 refits arch's default start did not converge, and a start that converged at least as high is "
      "used there" in m2, (m2, u2))

# another volatility model of arch keeps one start, with convergence read
vol._multi_start_fit = fake_msf
try:
    n_before = len(got_extra)
    ge14 = risk.var_garch(x14.iloc[:1020], 0.01, window=1000, refit_every=20, vol="EGARCH", o=1, show=False)
except Exception as e_:  # noqa: BLE001 (the fake fit has GARCH parameters: an EGARCH that reaches it raises)
    ge14 = pd.DataFrame({"VaR": [np.nan] * 1020})
    ge14.attrs["used"] = {"starts_per_refit": f"{type(e_).__name__}"}
finally:
    vol._multi_start_fit = _orig_msf
check("vol='EGARCH' does not go through the GARCH/GJR starts (one start, recorded in attrs['used']) and still has a VaR",
      len(got_extra) == n_before and ge14.attrs["used"]["starts_per_refit"] == 1 and ge14["VaR"].iloc[1000:].notna().all(),
      ge14.attrs["used"])


_ab.ARCHModel.fit = lambda self, *a, **k: _orig_fit(self, *a, **{**k, "options": {"maxiter": 1}})
try:
    gme = risk.var_garch(x14.iloc[:1040], 0.01, window=1000, refit_every=20, vol="EGARCH", o=1, show=False)
finally:
    _ab.ARCHModel.fit = _orig_fit
check("the convergence flag is read for another volatility model too: an EGARCH stopped after one iteration gives NaN "
      "in both blocks and the WARNING of 2 of 2 refits",
      gme[["VaR", "ES", "sigma"]].iloc[1000:].isna().all().all() and gme.attrs["used"]["n_not_converged"] == 2
      and any("2 of the 2 refits did not converge" in w["message"] for w in gme.attrs["warnings"]), gme.attrs["warnings"])
calls.clear()
vol._multi_start_fit = recorder
try:
    risk.var_garch(x14.iloc[:1040], 0.01, window=1000, refit_every=20, expanding=True, show=False)
    n_exp = [c_["n"] for c_ in calls]
    calls.clear()
    gz = risk.var_garch(x14.iloc[:1040], 0.01, window=1000, refit_every=20, mean="Zero", show=False)
    zero_ok = (len(calls) == 2 and all(c_["nested"] is not None and "mu" not in c_["nested"].params.index
                                       and "sigma2" in c_["nested"].params.index and "mu" not in c_["res"].params.index
                                       for c_ in calls) and [c_["n"] for c_ in calls] == [1000, 1000])
finally:
    vol._multi_start_fit = _orig_msf
check("expanding=True refits on all past returns (windows of 1000 and 1020), the default on the last 1000; with "
      "mean='Zero' the nested constant-variance fit has the same mean (no mu) and there is a VaR",
      n_exp == [1000, 1020] and zero_ok and gz["VaR"].iloc[1000:].notna().all(), (n_exp, zero_ok))
g_short = risk.var_garch(x14.iloc[:1000], 0.01, window=1000, show=False)
check("a series no longer than the window: every row NaN, no refit, and a WARNING that says so",
      g_short["VaR"].isna().all() and g_short.attrs["used"]["n_refits"] == 0
      and any(w["level"] == "warning" and "the series has 1000 returns and the window is 1000" in w["message"]
              for w in g_short.attrs["warnings"]), g_short.attrs["warnings"])


check("alpha is the violation probability: 0.99 (the confidence level) is refused by var_garch and by dq_test",
      "in (0, 0.5)" in raises_value(risk.var_garch, x14.iloc[:1010], 0.99, show=False)
      and "in (0, 0.5)" in raises_value(risk.dq_test, x14, x14.abs() + 1.0, 0.99)
      and "in (0, 0.5)" in raises_value(risk.dq_test, x14, x14.abs() + 1.0, 0.5)
      and "in (0, 0.5)" in raises_value(risk.var_garch, x14.iloc[:1010], 0.5, show=False)
      and "in (0, 0.5)" in raises_value(risk.backtest_var, pd.Series(np.zeros(300)), {"m": pd.Series(np.ones(300))},
                                        alpha=0.99, show=False))


# --- dq_test
def dq_ref(r, v, alpha, lags=4):
    """The DQ statistic by least squares (numpy's lstsq, which also gives the rank), written from Engle-Manganelli."""
    hit = (np.asarray(r) < -np.asarray(v)).astype(float) - alpha
    T = len(hit)
    X = np.column_stack([np.ones(T - lags)] + [hit[lags - k:T - k] for k in range(1, lags + 1)]
                        + [np.asarray(v, float)[lags:] / np.max(np.abs(v))])
    b, _, rank, _ = np.linalg.lstsq(X, hit[lags:], rcond=None)
    return float(hit[lags:] @ (X @ b) / (alpha * (1 - alpha))), int(rank)


rng14 = np.random.default_rng(2121404)
zz = rng14.standard_normal(900)
sg = np.exp(0.4 * np.sin(np.arange(900) / 25))
r_dq, v_dq = pd.Series(sg * zz), pd.Series(-sg * stats.norm.ppf(0.05))
d1 = risk.dq_test(r_dq, v_dq, 0.05)
dqr, rkr = dq_ref(r_dq, v_dq, 0.05)
check("dq_test: DQ is the quadratic form computed here by least squares, df the rank (6 with a VaR that varies), "
      "p_dq_chi2 the chi2(6) tail of earlier versions, and the keys are the documented ones",
      abs(d1["DQ"] - dqr) < 1e-9 * max(1.0, dqr) and d1["df"] == rkr == 6
      and abs(d1["p_dq_chi2"] - stats.chi2.sf(dqr, 6)) < 1e-9 and d1["n"] == 896 and d1["lags"] == 4
      and list(d1) == ["DQ", "df", "p_dq", "p_dq_chi2", "n", "lags", "n_sim", "seed", "warnings"] and d1["warnings"] == [],
      (d1, dqr, rkr))
# the simulated p, by a simulation written here with another generator and 4000 draws
g_ref = np.random.default_rng(99)
sims_ref = []
for _ in range(4000):
    hsim = g_ref.random(900) < 0.05
    r_sim = np.where(hsim, -v_dq.to_numpy() - 1.0, 0.0)          # a return below -VaR exactly on the drawn days
    sims_ref.append(dq_ref(r_sim, v_dq.to_numpy(), 0.05)[0])
p_ref = float(np.mean(np.array(sims_ref) >= d1["DQ"]))
band = 4 * math.sqrt(max(p_ref * (1 - p_ref), 0.01) * (1 / 999 + 1 / 4000))
check("dq_test: p_dq is the share of null draws (violations independent with probability alpha, the VaR path kept) "
      "with a DQ at least as large: within 4 simulation SEs of a simulation written here with 4000 draws; it is "
      "(1 + count) / 1000, the same with the same seed, and another seed gives another draw",
      abs(d1["p_dq"] - p_ref) < band and abs(d1["p_dq"] * 1000 - round(d1["p_dq"] * 1000)) < 1e-9
      and d1["p_dq"] >= 1 / 1000 and risk.dq_test(r_dq, v_dq, 0.05)["p_dq"] == d1["p_dq"]
      and d1["n_sim"] == 999 and d1["seed"] == 0
      and risk.dq_test(r_dq, v_dq, 0.05, n_sim=199, seed=3)["n_sim"] == 199
      and abs(risk.dq_test(r_dq, v_dq, 0.05, n_sim=199, seed=3)["p_dq"] * 200
              - round(risk.dq_test(r_dq, v_dq, 0.05, n_sim=199, seed=3)["p_dq"] * 200)) < 1e-9, (d1["p_dq"], p_ref, band))
check("dq_test: other seeds give other draws (6 seeds, more than one p)",
      len({risk.dq_test(r_dq, v_dq, 0.05, seed=k_)["p_dq"] for k_ in range(6)}) > 1)
d1m = risk.dq_test(r_dq * 1e-7, v_dq * 1e-7, 0.05)
check("dq_test in a tiny unit (returns and VaR times 1e-7): the rank is still 6 and DQ and p are the same (the VaR "
      "column is rescaled before the rank is decided)",
      d1m["df"] == 6 and abs(d1m["DQ"] - d1["DQ"]) < 1e-7 * max(1.0, d1["DQ"]) and d1m["p_dq"] == d1["p_dq"], d1m)
d1u = risk.dq_test(r_dq / 100, v_dq / 100, 0.05)
check("dq_test does not depend on the unit of the returns: decimals and percent give the same DQ, rank and p",
      abs(d1u["DQ"] - d1["DQ"]) < 1e-9 * max(1.0, d1["DQ"]) and d1u["df"] == d1["df"] and d1u["p_dq"] == d1["p_dq"], d1u)
r_k = pd.Series(rng14.standard_normal(600))
v_k = pd.Series(np.full(600, -stats.norm.ppf(0.05)))
dk = risk.dq_test(r_k, v_k, 0.05)
dkr, rkk = dq_ref(r_k, v_k, 0.05)
check("dq_test with a constant VaR (collinear with the constant): df is the rank, 5, not 6 as before v2.12.14, "
      "p_dq_chi2 is the chi2(5) tail and DQ the least-squares value",
      dk["df"] == rkk == 5 and abs(dk["DQ"] - dkr) < 1e-8 * max(1.0, dkr)
      and abs(dk["p_dq_chi2"] - stats.chi2.sf(dkr, 5)) < 1e-8 and 0 < dk["p_dq"] <= 1, (dk, dkr, rkk))
r_n = np.zeros(300)
r_n[[1, 2]] = -3.0
dn = risk.dq_test(pd.Series(r_n), pd.Series(np.full(300, 2.0)), 0.01)
check("dq_test with no violation after the first 4 days: p_dq and p_dq_chi2 are NaN and a notice says the DQ is then "
      "a fixed number, not a test",
      np.isnan(dn["p_dq"]) and np.isnan(dn["p_dq_chi2"]) and len(dn["warnings"]) == 1
      and dn["warnings"][0]["level"] == "notice"
      and "no violation after the first 4 days" in dn["warnings"][0]["message"]
      and "not a test" in dn["warnings"][0]["message"] and "kupiec_pof" in dn["warnings"][0]["action"], dn)
try:
    risk.dq_test(pd.Series(np.zeros(6)), pd.Series(np.ones(6)), 0.01)
    _short = ""
except ValueError as e_:
    _short = str(e_)
check("dq_test with 6 common days or fewer (lags + 2) raises with the count", "more than lags + 2 = 6" in _short
      and "got 6" in _short, _short)


check("dq_test: n_sim of 0, -1, 2.5 or True is refused with the reason; an infinite VaR is refused (it was taken for "
      "a constant VaR)",
      all("n_sim must be an int, the number of draws, 1 or more" in raises_value(risk.dq_test, r_dq, v_dq, 0.05, n_sim=k_)
          for k_ in (0, -1, 2.5, True))
      and "finite returns and VaR" in raises_value(risk.dq_test, r_dq, v_dq.where(v_dq.index != 50, np.inf), 0.05))
# a VaR that varies little around a large level is not a constant VaR (review r1, S3-2)
g_flat = np.sin(np.arange(900) / 7.0)
v_flat = pd.Series(1e6 * (1 + 1e-7 * g_flat))
r_flat = pd.Series(np.where(rng14.random(900) < 0.05, -2e6, 0.0))
hf = (r_flat.to_numpy() < -v_flat.to_numpy()).astype(float) - 0.05
Xf = np.column_stack([np.ones(896)] + [hf[4 - k:900 - k] for k in range(1, 5)] + [g_flat[4:] - g_flat[4:].mean()])
bf, _, rkf, _ = np.linalg.lstsq(Xf, hf[4:], rcond=None)
dqf = float(hf[4:] @ (Xf @ bf) / (0.05 * 0.95))
d_flat = risk.dq_test(r_flat, v_flat, 0.05)
d_c13 = risk.dq_test(r_flat, pd.Series(1e6 * (1 + 1e-13 * g_flat)), 0.05)
check("dq_test with a VaR that varies by 1e-7 of its level: rank 6 and the DQ of the regression on the centred "
      "variation, computed here (before the review, divided by its level only, it was taken for constant below 1e-5); "
      "deviations of 1e-13 of the level are rounding, and the rank is 5",
      d_flat["df"] == rkf == 6 and abs(d_flat["DQ"] - dqf) < 1e-6 * max(1.0, dqf) and d_c13["df"] == 5,
      (d_flat["DQ"], dqf, d_flat["df"], d_c13["df"]))
# ties and the law of the testable draws: a short sample with a constant VaR, where the DQ takes few values and one
# draw in six has no violation after day 4 (review r1, S3-1 and S3-9)
r_t = np.zeros(40)
r_t[[9, 25]] = -3.0
v_t = np.full(40, 2.0)
d_t = risk.dq_test(pd.Series(r_t), pd.Series(v_t), 0.05, n_sim=1999)
g_t = np.random.default_rng(4242)
ref_all = []
for _ in range(8000):
    hs = g_t.random(40) < 0.05
    ref_all.append((dq_ref(np.where(hs, -3.0, 0.0), v_t, 0.05)[0], bool(hs[4:].any() and not hs[4:].all())))
dq_all = np.array([a_ for a_, _ in ref_all])
tst = np.array([b_ for _, b_ in ref_all])
tol_t = 1e-9 * max(1.0, d_t["DQ"])
p_cond = float(np.mean(dq_all[tst] >= d_t["DQ"] - tol_t))
p_strict = float(np.mean(dq_all[tst] > d_t["DQ"] + tol_t))
p_unc = float(np.mean(dq_all >= d_t["DQ"] - tol_t))
se_t = math.sqrt(p_cond * (1 - p_cond) * (1 / 1999 + 1 / tst.sum()))
check("dq_test on 40 days with a constant VaR: p_dq is the share of TESTABLE null draws with a DQ at least as large "
      "(ties included), within 4 simulation SEs of a simulation written here; counting the ties out, or the draws "
      "that are not a test in, gives another p in this case (more than 6 and more than 4 SEs away)",
      abs(d_t["p_dq"] - p_cond) < 4 * se_t and p_cond - p_strict > 6 * se_t and abs(p_cond - p_unc) > 4 * se_t
      and d_t["n_sim"] == 1999, (d_t["p_dq"], p_cond, p_strict, p_unc, se_t))
r_r = np.zeros(30)
r_r[9] = -3.0
d_none = risk.dq_test(pd.Series(r_r), pd.Series(np.full(30, 2.0)), 1e-6, n_sim=20)
check("dq_test when no null draw is testable (alpha 1e-6, 30 days): p_dq is NaN, not 1, n_sim is 0 and the notice says "
      "so (review r2)",
      d_none["n_sim"] == 0 and np.isnan(d_none["p_dq"])
      and any(w["level"] == "notice" and "only 0 of the 4000 null draws were testable" in w["message"]
              and "p_dq is NaN" in w["message"] for w in d_none["warnings"]), d_none)
d_rare = risk.dq_test(pd.Series(r_r), pd.Series(np.full(30, 2.0)), 1.5e-4, n_sim=50)
nt = [w["message"] for w in d_rare["warnings"] if "null draws were testable" in w["message"]]
drawn_ = int(nt[0].split(" of the ")[1].split(" null draws")[0]) if nt else -1
check("dq_test when few null draws are testable (alpha 1.5e-4, 30 days, 50 asked): the draws stop at 200 times the "
      "number asked (10,000, up to one block more), n_sim is the number of testable draws used (some, fewer than 50), "
      "p_dq is (1 + count) / (n_sim + 1) and the notice gives the counts and that floor",
      0 < d_rare["n_sim"] < 50 and 10000 <= drawn_ < 10050
      and abs(d_rare["p_dq"] * (d_rare["n_sim"] + 1) - round(d_rare["p_dq"] * (d_rare["n_sim"] + 1))) < 1e-9
      and d_rare["p_dq"] >= 1 / (d_rare["n_sim"] + 1) and len(nt) == 1
      and f"only {d_rare['n_sim']} of the {drawn_} null draws were testable" in nt[0]
      and f"fewer than the 50 asked: p_dq cannot be below {1 / (d_rare['n_sim'] + 1):.3g}" in nt[0], d_rare)
# backtest_var: 6 common days (review r1, S3-3), and days without a VaR inside the sample (S3-6)
r_6 = pd.Series([0.0, 0.0, 0.0, 0.0, -3.0, 0.0])
buf6 = io.StringIO()
try:
    with contextlib.redirect_stdout(buf6):
        t6_ = risk.backtest_var(r_6, {"m": pd.Series(np.full(6, 2.0))}, alpha=0.01)
    m6_ = " | ".join(w["message"] for w in t6_.attrs["warnings"]["m"])
    six = bool(np.isnan(t6_.loc["m", "p_dq"]) and t6_.loc["m", "n"] == 6
               and "6 common days: the DQ test needs more than 6" in m6_ and "a violation every day" not in m6_
               and "DQ not testable (6 common days)" in buf6.getvalue() and "constant hits" not in buf6.getvalue())
except Exception as e_:  # noqa: BLE001
    six = f"{type(e_).__name__}: {e_}"
check("backtest_var with 6 common days (dq_test needs more than 6): a table with p_dq NaN, not an error, and the notice "
      "and the printed line give that reason, not 'a violation every day' (the hits after day 4 vary here)",
      six is True, (six, buf6.getvalue()[-300:]))
v_gap = v_dq.copy()
v_gap.iloc[300:350] = np.nan
v_late = v_dq.copy()
v_late.iloc[:100] = np.nan
v_end = v_dq.copy()
v_end.iloc[300:350] = np.nan
v_end.iloc[-30:] = np.nan
te_ = risk.backtest_var(r_dq, {"end": v_end, "full": v_dq}, alpha=0.05, show=False)
r_nan = r_dq.copy()
r_nan.iloc[300:305] = np.nan          # five of the days without a VaR have no return either: not counted
tn_ = risk.backtest_var(r_nan, {"end": v_end, "full": v_dq}, alpha=0.05, show=False)
check("backtest_var: a block without a VaR at the end of the sample counts too (review r2: a failed last refit of "
      "var_garch): 50 days inside and 30 at the end are 80 days in the NOTICE, and 820 common days; a day with "
      "neither a return nor a VaR is not counted (five of them: 75)",
      te_.loc["end", "n"] == 820 and te_.loc["full", "n"] == 820
      and any("80 days after this model's first VaR have none" in w["message"] for w in te_.attrs["warnings"]["end"])
      and not any("first VaR have none" in w["message"] for w in te_.attrs["warnings"]["full"])
      and tn_.loc["end", "n"] == 820
      and any("75 days after this model's first VaR have none" in w["message"] for w in tn_.attrs["warnings"]["end"]),
      (te_.attrs["warnings"], tn_.attrs["warnings"]))
tg = risk.backtest_var(r_dq, {"gap": v_gap, "late": v_late}, alpha=0.05, show=False)
check("backtest_var: 50 days without a VaR inside a model's sample are a NOTICE for that model with the count (they "
      "are dropped from every model: 750 common days); a model that only starts later has no such notice",
      tg.loc["gap", "n"] == 750 and tg.loc["late", "n"] == 750
      and any(w["level"] == "notice" and "50 days after this model's first VaR have none" in w["message"]
              for w in tg.attrs["warnings"]["gap"])
      and not any("first VaR have none" in w["message"] for w in tg.attrs["warnings"]["late"]), tg.attrs["warnings"])


# size at 5% with the true conditional VaR of a GARCH, 99% VaR on 250 days (the Basel case): 400 samples. Measured
# before on other seeds (claude/scripts/v21214/m4 of the development repository): simulated p 4.75% of 2000, chi2 9.6%
def garch_var(seed, n, alpha, a=0.08, b=0.87):
    g_ = np.random.default_rng(seed)
    z_ = g_.standard_normal(n + 300)
    s2 = np.empty(n + 300)
    s2[0] = 1.0
    for t_ in range(1, n + 300):
        s2[t_] = (1 - a - b) + a * s2[t_ - 1] * z_[t_ - 1] ** 2 + b * s2[t_ - 1]
    s_ = np.sqrt(s2[300:])
    return pd.Series(s_ * z_[300:]), pd.Series(-s_ * stats.norm.ppf(alpha))


rej_mc, rej_chi = [], []
for i_ in range(400):
    rr_, vv_ = garch_var(7_140_000 + i_, 250, 0.01)
    d_ = risk.dq_test(rr_, vv_, 0.01, seed=i_)
    rej_mc.append(bool(d_["p_dq"] < 0.05))            # NaN (not testable) counts as no rejection
    rej_chi.append(bool(d_["p_dq_chi2"] < 0.05))
check("dq_test size at 5%, true 99% VaR on 250 days, 400 samples: the simulated p rejects in at most 8.3% (5% plus 3 "
      "SEs, fixed before the run) and the chi2 p of earlier versions in more than 6% and more often than it",
      np.mean(rej_mc) <= 0.083 and np.mean(rej_chi) > 0.06 and np.mean(rej_chi) > np.mean(rej_mc),
      (np.mean(rej_mc), np.mean(rej_chi)))

# among the samples with a p, where many have none: constant true VaR at 99%, 100 days (about 37% of samples are not
# testable). Measured before on other seeds: 5.7% of 1,825 reported p (resume_m4_condicional.log); with the law of all
# draws, 7.4% (review r1) and 6.8% to 7.0% (review r2)
g_c = np.random.default_rng(2121406)
rep_p = []
for i_ in range(2500):
    d_ = risk.dq_test(pd.Series(g_c.standard_normal(100)), pd.Series(np.full(100, -stats.norm.ppf(0.01))), 0.01, seed=i_)
    if not np.isnan(d_["p_dq"]):
        rep_p.append(d_["p_dq"] < 0.05)
check("dq_test among the samples with a p (constant true 99% VaR, 100 days, 2,500 samples, about 1,550 with a p): the "
      "simulated p rejects in at most 6.3% (5% plus 2.4 SEs, fixed before the run)",
      1400 < len(rep_p) < 1700 and np.mean(rep_p) <= 0.063, (len(rep_p), np.mean(rep_p)))

# backtest_var uses the simulated p and says so
buf_b = io.StringIO()
with contextlib.redirect_stdout(buf_b):
    tb14 = risk.backtest_var(r_dq, {"m": v_dq}, alpha=0.05)
check("backtest_var: p_dq is dq_test's simulated p (seed 0), and the header says p_dq is simulated under H0, no longer "
      "'asymptotic'",
      tb14.loc["m", "p_dq"] == d1["p_dq"] and "p_dq simulated under H0 (v2.12.14)" in buf_b.getvalue()
      and "asymptotic" not in buf_b.getvalue(), buf_b.getvalue()[:300])


print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
