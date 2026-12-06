"""
causal.event_study with a window wider than the data (v2.11.3).

Until v2.11.2 a window with an event time at which no treated row exists (leads or lags beyond the panel, or a gap)
stopped inside linearmodels with "exog does not have full column rank", with or without binned endpoints, and nothing
said which event time was missing. Now the empty event times are left out of the regression, their rows are NaN,
"empty_k" lists them and a WARNING names them and the event times the data have; did_sensitivity.honest_did_from
refuses such an output by name.

The reference of every number is the same function on the window that fits the data exactly.

Run from the repository root:  python3 tests/test_event_study_window.py
Needs: numpy, pandas, linearmodels.
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
import numpy as np
import pandas as pd

import causal
import did_sensitivity as ds

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


def panel(n_units=60, T=10, cohorts=(5, 6, 7), never=0.3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        g = np.nan if rng.random() < never else rng.choice(cohorts)
        a = rng.normal()
        for t in range(1, T + 1):
            eff = 0.0 if np.isnan(g) or t < g else 1.0 + 0.2 * (t - g)
            rows.append((i, t, g, a + 0.1 * t + eff + rng.normal(scale=0.5)))
    return pd.DataFrame(rows, columns=["id", "t", "g", "y"])


def run(df, **kw):
    """(result or exception, printed text, warning texts)."""
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf):
        warnings.simplefilter("always")
        try:
            r = causal.event_study(df, "id", "t", "y", "g", **kw)
        except Exception as e:  # noqa: BLE001
            r = e
    return r, buf.getvalue(), [str(i.message) for i in w]


df = panel()
rel = (df["t"] - df["g"]).dropna()
lo, hi = int(rel.min()), int(rel.max())
check("the design: treated event times run from -6 to 5", (lo, hi) == (-6, 5), (lo, hi))
exact, text0, w0 = run(df, leads=6, lags=5, bin_endpoints=False, show=True)
check("the window that fits: empty_k is [], no WARNING printed and no warning raised",
      exact["empty_k"] == [] and "WARNING" not in text0 and not any("event_study" in m for m in w0), (text0[-300:], w0))

for leads, lags, want in ((8, 8, [-8, -7, 6, 7, 8]), (9, 5, [-9, -8, -7]), (6, 7, [6, 7]), (12, 12, None)):
    want = want if want is not None else [k for k in range(-12, 13) if k < lo or k > hi]
    for binned in (False, True):
        r, text, w = run(df, leads=leads, lags=lags, bin_endpoints=binned, show=False)
        lab = f"leads={leads}, lags={lags}, bin_endpoints={binned}"
        if isinstance(r, Exception):
            check(f"{lab}: runs (v2.11.2: 'exog does not have full column rank')", False, repr(r)[:200])
            continue
        tab = r["coefs"]
        est_k = [k for k in tab.index if k not in want]
        check(f"{lab}: runs; empty_k is exactly the event times without data, and their rows are NaN",
              r["empty_k"] == want and tab.loc[want, ["coef", "se", "ci_low", "ci_high"]].isna().all().all()
              and tab.loc[est_k, "coef"].notna().all(), (r["empty_k"], want))
        check(f"{lab}: the estimated coefficients, their SEs and the pre-trend p equal those of the window that fits "
              "(1e-10), and event_time_range is (-6, 5)",
              np.allclose(tab.loc[est_k, ["coef", "se"]].to_numpy(), exact["coefs"].loc[est_k, ["coef", "se"]].to_numpy(),
                          rtol=1e-10, atol=1e-12)
              and abs(r["pretrend_p"] - exact["pretrend_p"]) < 1e-10 and r["event_time_range"] == (lo, hi),
              (r["pretrend_p"], exact["pretrend_p"]))
        check(f"{lab}, show=False: one warning that names the empty event times, the data's range, the window asked "
              "for and the leads and lags that fit",
              sum("event_study: no treated observation at k = " in m for m in w) == 1
              and any(str(want) in m and "from -6 to 5" in m and f"[-{leads}, {lags}]" in m and "leads=6, lags=5" in m
                      and "gap inside" not in m for m in w), w)

r, text, w = run(df, leads=8, lags=8, bin_endpoints=False, show=True)
check("show=True: the same text as a WARNING line after the table, NaN rows in the table, and no Python warning of "
      "the function's own (the text is already on the screen)",
      "  WARNING: no treated observation at k = [-8, -7, 6, 7, 8]: the data have event times from -6 to 5, the window "
      "asked for is [-8, 8]." in text and "NaN" in text and "leads=6, lags=5." in text
      and not any(m.startswith("event_study:") for m in w), (text[-700:], w))

gap = df.copy()
gap.loc[(gap["t"] - gap["g"]) == 2, "y"] = np.nan         # no treated row with an observed outcome at k = 2
ref_gap, _, _ = run(gap, leads=6, lags=5, bin_endpoints=False, show=False)
r, text, w = run(gap, leads=7, lags=5, bin_endpoints=False, show=False)
check("a gap inside the data (the outcome missing at k = 2) and a lead beyond them: empty_k = [-7, 2], the message "
      "calls k = [2] a gap inside the data and gives the leads and lags that fit",
      not isinstance(r, Exception) and r["empty_k"] == [-7, 2]
      and any("k = [2] is a gap inside the data" in m and "leads=6, lags=5" in m for m in w), (r, w))
check("  ... with the gap alone (the window fits): empty_k = [2], the gap is named and no leads/lags are suggested",
      ref_gap["empty_k"] == [2] and np.isnan(ref_gap["coefs"].loc[2, "coef"]), ref_gap["empty_k"])
_, _, wg = run(gap, leads=6, lags=5, bin_endpoints=False, show=False)
check("  ... its message has the gap and no 'the window stops where the data stop'",
      any("k = [2] is a gap inside the data" in m and "the window stops where the data stop" not in m for m in wg), wg)

none = df.assign(g=np.nan)
r, _, _ = run(none, leads=3, lags=3, show=False)
check("no treated unit at all: a ValueError that says no coefficient can be estimated and that the event time is "
      "missing everywhere (not a rank error)",
      isinstance(r, ValueError) and "there is no coefficient to estimate" in str(r) and "is missing on every row" in str(r),
      repr(r)[:300])
far = df.copy()
far.loc[(far["t"] - far["g"]).between(-3, 3) & ((far["t"] - far["g"]) != -1), "y"] = np.nan
r, _, _ = run(far, leads=3, lags=3, bin_endpoints=False, show=False)
check("no treated row with an outcome inside the window (but some outside): a ValueError that gives the event times "
      "the data have", isinstance(r, ValueError) and "the data cover event times -6 to 5" in str(r), repr(r)[:300])

wide, _, _ = run(df, leads=8, lags=8, bin_endpoints=False, show=False)
try:
    ds.honest_did_from(wide, show=False)
    msg = "no error"
except ValueError as e:
    msg = str(e)
check("honest_did_from on an event study with empty event times: refused by name, with the k that are empty and the "
      "leads and lags to use (not the 'dropped by the fixed effects' text of the no-never-treated case)",
      "is wider than the data" in msg and "[-8, -7, 6, 7, 8]" in msg and "leads=6, lags=5, bin_endpoints=False" in msg
      and "dropped by the fixed effects" not in msg, msg)
h = ds.honest_did_from(exact, M=[0.5], show=False)
check("honest_did_from on the window that fits still runs", "table" in h and len(h["table"]) == 1, list(h)[:5])

# ---- review r1-B -------------------------------------------------------------------------------------------------
# S1-1: a reference with no treated row. Truth of the panel: effect 1 + 0.2k from k = 0, no pre-trend.
good, _, _ = run(df, leads=6, lags=5, show=False)
for kw, what in ((dict(leads=8, lags=8, ref=-8), "outside the data, wide window"),
                 (dict(leads=7, lags=5, ref=-7), "outside the data, window one lead too long")):
    r, _, _ = run(df, show=False, **kw)
    check(f"ref with no treated row ({what}): a ValueError that names the reference and the event times the data "
          "have, instead of coefficients normalized on another period",
          isinstance(r, ValueError) and f"at the reference k = {kw['ref']}" in str(r) and "from -6 to 5" in str(r)
          and "ref=" in str(r), repr(r)[:300])
one = panel(cohorts=(5,), seed=3)
one.loc[(one["t"] == 4) & one["g"].notna(), "y"] = np.nan          # the outcome is missing at k = -1 on every treated unit
r, _, _ = run(one, leads=4, lags=5, show=False)
check("the default ref = -1 when the treated have no outcome at k = -1: the same ValueError",
      isinstance(r, ValueError) and "at the reference k = -1" in str(r) and "from -4 to 5" in str(r), repr(r)[:300])
check("  ... and a ref that has rows still runs with the truth in reach: coefficient at k = 0 within 0.25 of 1, the "
      "pre-trend test does not reject at 1%", not isinstance(good, Exception)
      and abs(good["coefs"].loc[0, "coef"] - 1.0) < 0.25 and good["pretrend_p"] > 0.01,
      None if isinstance(good, Exception) else (good["coefs"].loc[0, "coef"], good["pretrend_p"]))
r2, _, _ = run(df, leads=6, lags=5, ref=-3, show=False)
check("  ... and another ref inside the data is accepted (k = -3 is the zero row)",
      not isinstance(r2, Exception) and r2["coefs"].loc[-3, "coef"] == 0.0, repr(r2)[:200])

# S3-9: the window asked for and the one estimated
w8, _, _ = run(df, leads=8, lags=8, bin_endpoints=False, show=False)
check("'window' has the window asked for and the first and last event time with a coefficient",
      w8["window"] == {"asked": (-8, 8), "estimated": (-6, 5)} and good["window"] == {"asked": (-6, 5), "estimated": (-6, 5)},
      (w8["window"], good["window"]))

# S2-1: a gap inside the data is not "a window wider than the data"
gap = panel(cohorts=(5,), seed=4)
gap.loc[(gap["t"] == 8) & gap["g"].notna(), "y"] = np.nan          # k = 3
rg, _, wg = run(gap, leads=4, lags=5, bin_endpoints=False, show=False)
try:
    ds.honest_did_from(rg, show=False)
    msg = "no error"
except ValueError as e:
    msg = str(e)
check("honest_did_from on an event study with a gap inside the data: says the gap and where the data are, and does "
      "not call the window wider than the data nor suggest the same leads and lags again",
      rg["empty_k"] == [3] and "k = [3], inside the event times the data have (-4 to 5)" in msg
      and "wider than the data" not in msg and "leads=" not in msg, msg)

# S3-1: data that do not have the event date
post = df[df["g"].isna() | (df["t"] - df["g"] >= 2)]
rp, _, wp = run(post, leads=0, lags=9, ref=2, show=False)
text = " ".join(wp)
check("data with post periods only (event times 2 to 5): the warning does not offer leads and lags that leave the "
      "same k empty; it says the data do not have the event date",
      not isinstance(rp, Exception) and rp["empty_k"][:2] == [0, 1] and "do not have the event date" in text
      and "the window stops where the data stop" not in text, text[:400])
check("  ... while with data on both sides of the event date the suggestion is still made",
      any("the window stops where the data stop with leads=6, lags=5" in m for m in run(df, leads=8, lags=8, show=False)[2]))

# mutant es_used_rows_no_controls: a control missing on every treated row of one event time
ctl = df.copy()
ctl["x"] = np.random.default_rng(9).normal(size=len(ctl))
ctl.loc[(ctl["t"] - ctl["g"]) == 2, "x"] = np.nan
rc, _, _ = run(ctl, leads=6, lags=5, controls=["x"], bin_endpoints=False, show=False)
check("a control missing on every treated row at k = 2: that event time has no row in the regression and is listed "
      "in empty_k (the rows are counted after the controls)",
      not isinstance(rc, Exception) and rc["empty_k"] == [2] and np.isnan(rc["coefs"].loc[2, "coef"]), repr(rc)[:300])

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
