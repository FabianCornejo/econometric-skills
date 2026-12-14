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
try:
    lrv, _ = es._lrv_prewhitened(col)
    ok_lrv = bool(np.isnan(lrv) or (np.isfinite(lrv) and lrv >= 0))
except Exception as e:  # noqa: BLE001
    lrv, ok_lrv = repr(e), False
# NaN with numpy 2.5.3 (the residual is exactly constant but one value) and a small finite number with the numpy of the
# CI's "latest" and Windows jobs (CI run 49003467092): the property that holds everywhere is "no exception" (lesson 14
# of v2.12.6: a degenerate case can depend on the numpy version)
check("_lrv_prewhitened on the same column: no exception (NaN or a finite non-negative value, by numpy version)",
      ok_lrv, lrv)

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

# ============================================================ documentation, CHANGELOG and version
import inspect  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import dependence as dp  # noqa: E402
import reporting  # noqa: E402
import risk  # noqa: E402
import volatility as vo  # noqa: E402

chg = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
heads = re.findall(r"^## (v[\d.]+) — ", chg, re.M)
entry = chg[chg.index("## v2.12.7 — "):chg.index("## v2.12.6 — ")] if "## v2.12.7 — " in chg else ""
mk = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))["plugins"][0]
vt = lambda v: tuple(int(x_) for x_ in v.lstrip("v").split("."))  # noqa: E731
# v2.12.8: "2.12.7 or later" (a test that fixes the latest version breaks in the next one; lesson of v2.6.8)
check("version 2.12.7 or later in marketplace.json and reporting.SKILL_VERSION (equal), the CHANGELOG with v2.12.7 "
      "above v2.12.6",
      mk["version"] == reporting.SKILL_VERSION and vt(reporting.SKILL_VERSION) >= (2, 12, 7)
      and heads.index("v2.12.7") < heads.index("v2.12.6"))
check("the v2.12.7 entry says the fixes of review r2 of v2.12.6 had no review of their own until review r3, and what it "
      "found", "had no review of their own until this one" in entry and "one S1 and one S2" in entry)
# v2.12.8: the README and the marketplace carry the count of the newest entry, not of v2.12.7
newest = chg[chg.index("## " + heads[0] + " — "):chg.index("## " + heads[1] + " — ")]
m_chk = re.search(r"\*\*Checks:\*\* (\d+) in", newest)
readme = (ROOT / "README.md").read_text(encoding="utf-8")
check("the check count of the newest CHANGELOG entry is the README's and the marketplace description's",
      m_chk is not None and f"**{m_chk.group(1)} checks**" in readme and f"{m_chk.group(1)} tested checks" in mk["description"],
      m_chk and m_chk.group(1))
val = (ROOT / "VALIDATION.md").read_text(encoding="utf-8")
lv = re.search(r"level A (\d+), level B (\d+), level C (\d+), level D (\d+)", val)
# v2.12.10: the newest entry that declares the levels, not the v2.12.7 one (a historical entry compared with the
# current file passes only while no later release moves a level; v2.12.10 moved 25)
def _entry(h):
    a = chg.index("## " + h + " — ")
    b = chg.find("\n## v", a + 4)
    return chg[a:b if b > 0 else len(chg)]


k_lv = next(k for k, h in enumerate(heads) if "**Levels in `VALIDATION.md` after this release**" in _entry(h))
check("the levels of the newest CHANGELOG entry that declares them (v2.12.7 or later) are those of VALIDATION.md",
      lv is not None and k_lv <= heads.index("v2.12.7")
      and f"A replicated against a fixed reference: {lv.group(1)}; B known truth: {lv.group(2)}; "
      f"C execution only: {lv.group(3)}; D no test: {lv.group(4)}" in _entry(heads[k_lv]), lv and lv.groups())
rules = (ROOT / "econometrics" / "references" / "interpretation-rules.md").read_text(encoding="utf-8")
sec = rules[rules.index("## Rules added in v2.12.7"):rules.index("## Rules added in v2.12.2")]
src_vol = inspect.getsource(vo)
check("the rules of v2.12.7 are carried by the functions: the Basel size in kupiec_pof's docstring, the EGARCH warning "
      "below 500 and the nested-model warning in garch_fit's text",
      "9.5%" in sec and "9.5% with 250 days at alpha = 1%" in risk.kupiec_pof.__doc__
      and "fewer than 500 returns" in sec and "EGARCH with {len(sc)} returns, fewer than {EGARCH_MIN_N}" in src_vol
      and "stopped short" in sec and "stopped short of the" in src_vol)
check("the docstring of rank_correlations states the rule of the monotone column (review r3, S3-6)",
      "monotone" in dp.rank_correlations.__doc__ and "price index" in dp.rank_correlations.__doc__)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
