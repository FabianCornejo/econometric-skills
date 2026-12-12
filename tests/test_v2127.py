"""v2.12.7: regressions of the corrections of review r3 of v2.12.6 that live in shared code, and checks of the
documentation, the CHANGELOG and the version.

The tests of the functions themselves are in their module files (T4): tests/test_dependence.py (G1, the monotone
column), tests/test_backtest.py (G2, S3-1, S3-2, S3-4), tests/test_risk.py (exact Kupiec and Christoffersen,
realized_volatility, expected_shortfall_historical) and tests/test_volatility.py (EGARCH starts, QML of
variance_dummies). This file keeps G3: estimation._andrews_bandwidth divided by zero when a column was constant but
for its last value, and emm and indirect_inference, which call it to fill `used` even without hac_lags="andrews",
raised ZeroDivisionError.

Run from the repository root:  python3 tests/test_v2127.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import numpy as np  # noqa: E402

import estimation as es  # noqa: E402

warnings.simplefilter("ignore")
results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


# ============================================================ G3 (review r3 of v2.12.6, S3-5)
col = np.r_[np.full(99, 0.0), 1.0] - 0.01                 # constant but for its last value (the reviewer's case, i5_lrv.py)
try:
    es._andrews_bandwidth(col[:, None], "bartlett")
    msg = ""
except ValueError as e:
    msg = str(e)
except Exception as e:  # noqa: BLE001
    msg = "OTHER " + repr(e)
check("_andrews_bandwidth on a column constant but for its last value: ValueError with the skill's message "
      "(it was ZeroDivisionError)", "constant but for its last value" in msg and not msg.startswith("OTHER"), msg)
lrv, _ = es._lrv_prewhitened(col)
check("_lrv_prewhitened on the same column: NaN, no exception", np.isnan(lrv), lrv)

g = np.random.default_rng(55)
yobs = g.normal(size=100)
shocks = [g.normal(size=100) for _ in range(10)]


def sim(theta, sh):
    return theta[0] + sh


def stat(d):
    return np.array([np.mean(d), np.mean(d ** 2)])


infl_bad = np.c_[yobs - yobs.mean(), col - col.mean()]
for hl in (None, 2):
    try:
        r = es.indirect_inference(sim, shocks, yobs, stat, [0.0], influence=infl_bad, hac_lags=hl, show=False)
        ok, info = np.isfinite(float(r["params"].iloc[0])), r["params"]
    except Exception as e:  # noqa: BLE001
        ok, info = False, repr(e)
    check(f"indirect_inference with an influence column constant but its last value, hac_lags={hl!r}: an estimate, "
          "no ZeroDivisionError (review r3, S3-5)", ok, info)
try:
    es.indirect_inference(sim, shocks, yobs, stat, [0.0], influence=infl_bad, hac_lags="andrews", show=False)
    m2 = ""
except ValueError as e:
    m2 = str(e)
except Exception as e:  # noqa: BLE001
    m2 = "OTHER " + repr(e)
check("the same with hac_lags='andrews': ValueError saying to pass hac_lags as a number",
      "pass hac_lags as a number" in m2 and not m2.startswith("OTHER"), m2)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
