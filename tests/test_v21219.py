"""v2.12.19: the innovations of state_space.unobserved_components are checked with the robust Ljung-Box;
ts_univariate.ts_identify prints the false-alarm rate of a candidate and what was measured when its two cutoffs
disagree; forecasting.auto_arima checks the seasonal lag and says how often AICc finds terms in noise;
forecasting.rolling_origin refuses a hole in the regressors: the release's own checks.

The functions are tested in the files of their module (T4): tests/test_state_space.py, tests/test_ts_univariate.py and
tests/test_forecasting.py, sections "v2.12.19". This file holds what belongs to the release: the version, the
CHANGELOG entry with each measured number once (the measurements are in claude/scripts/v21219 of the development
repository), the sentences that carry measured numbers in the docstrings, the rules and the references, the rows of
VALIDATION.md, and that SKILL.md is the one of v2.12.18 (no routing round).

Run from the repository root:  python3 tests/test_v21219.py
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import forecasting as fc  # noqa: E402
import reporting  # noqa: E402
import state_space as ss  # noqa: E402
import ts_univariate as tu  # noqa: E402
import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def flat(text):
    return " ".join((text or "").split())


def missing(text, words, n=1):
    return [w for w in words if text.count(w) != n]


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.19 — ", 1)[1].split("\n## v2.12.18 — ", 1)[0] if "## v2.12.19 — " in cl else ""
check("version 2.12.19 or later in reporting.py and the marketplace; the v2.12.19 entry of the CHANGELOG exists, before "
      "v2.12.18's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 19)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 19) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.19 — ") < cl.index("## v2.12.18 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("In 69 cells without autocorrelation", "rejected 4.0% to 10.0% at 5% with a constant variance and 8.1% to 55.0%",
       "rejected 1.5% to 6.8% (1.5% to 3.8% with a latent AR: conservative)", "took it up to 10.0% and 13.0%",
       "53% against an AR(1) measurement error of 0.5 (34% when that error is also GARCH) and 84%",
       "with 10% of the dates missing: 3.5% to 4.2%",
       "in 0.8% to 6.0% of the series with a constant variance and in 4.3% to 52.2% of the others",
       "in 11.2% to 16.6% of them with n 200 to 2,000 and in 5.0% to 13.4% with n 20 to 100",
       "the two-band order was the right one in 50% to 100% and the classical one in 0% to 18%",
       "the classical order was the right one in 49% to 83% and the two-band one in 1% to 14%",
       "in 8% to 24% of them with n 100, the classical bands alone in 23% to 28%",
       "the classical one was right in 44% to 92% with n up to 500",
       "24 lags with period 12, 14 with period 7, 10 as before with period 4 or none",
       "rejected 4.0% to 7.8% with period 12 (3.2% to 6.0% with 10 lags) and 3.8% to 6.0% with period 7 (3.8% to 7.2%)",
       "in 32.2% to 97.5% of samples with a coefficient of 0.3 (11.0% to 16.5% with 10 lags) and in 78.8% to 100% "
       "with 0.5 (24.8% to 36.2%)", "the 14 lags lost up to 6 points of power",
       "in 65.3% (iid, n 200), 68.0% (iid, n 500) and 83.3% (GARCH errors, n 500) of 150 series",
       "three or more terms in 47.3% to 65.3% of them; by BIC, in 7.3% to 12.7%",
       "The backlog had 41% to 47%, measured in v2.12.3 with p and q up to 2",
       "\"No supported index is available\"", "the rule of the two bands did not change",
       "the default criterion did not change (backlog)",
       "Estimates, forecasts and every other number are the same as in v2.12.18")
check(f"CHANGELOG v2.12.19: each of these numbers and sentences is there once ({len(_cw)} phrases; not every sentence "
      "of the entry is read)", missing(entry, _cw) == [], missing(entry, _cw))
check("CHANGELOG v2.12.19 has the sections 'What changes for a script written before', 'Levels in `VALIDATION.md` after "
      "this release', 'Checks' and 'Not done (backlog)', and says that SKILL.md did not change",
      missing(entry, ("**What changes for a script written before:**", "**Levels in `VALIDATION.md` after this release**",
                      "**Checks:**", "**Not done (backlog):**", "`SKILL.md` did not change")) == [], entry[:200])
_du = flat(ss.unobserved_components.__doc__)
check("unobserved_components' docstring: the two keys, the reference without discount and the measured numbers, once each",
      missing(_du, ('"ljung_box_robust_p"', "read against chi2(lags) with nothing discounted for the estimated parameters",
                    "the robust test rejected 1.5% to 6.8% at 5% (1.5% to 3.8% with a latent AR: conservative)",
                    "4.0% to 10.0% with a constant variance and 8.1% to 55.0% with a variance that changes",
                    "up to 10.0% (chi2(lags - k + 1)) and 13.0% (chi2(lags - k))",
                    "53% with an AR(1) measurement error of 0.5 (34% when that error is also GARCH) and 84% with a fixed "
                    "seasonal of period 12 left out", "Not rejecting is not evidence of no autocorrelation")[1:]) == []
      and _du.count('"ljung_box_robust_p"') == 2 and '("ljung_box_p" is the classical one, as before v2.12.19)' in _du,
      _du[-900:])
_src_ss = inspect.getsource(ss.unobserved_components)
check("unobserved_components: the sentence of the NOTICE, read in the function's source, carries the measured shares "
      "(8% to 55%, 1.5% to 6.8%, and 1% to 6% with a constant variance)",
      missing(flat(_src_ss.replace('"\n', "").replace('"', "")),
              ("(8% to 55% of simulated series, where the robust one rejected 1.5% to 6.8%)",)) == []
      and "the two disagree in this way in 1% to 6% of series" in flat(_src_ss.replace('"', "")), "")
_dq = flat(vol._robust_q.__doc__)
check("_robust_q's docstring says what pairwise does, and that without it a missing value gives NaN as before",
      missing(_dq, ("each lag uses only the products of two observed values k positions apart",
                    "With pairwise=False a missing value gives (nan, nan, t), as before")) == [], _dq[-400:])
_dt = flat(tu.ts_identify.__doc__)
check("ts_identify's docstring: the rate printed after a candidate and which order is right when the two differ, with "
      "the measured shares once each; the constants of the printed sentences have the same numbers",
      missing(_dt, ("11% to 17% with n = 200 to 2000 and 5% to 13% with n = 20 to 100",
                    "the two-band order is never the larger one, and the kind of variance alone does not decide",
                    "in 50% to 100% of the disagreements and the classical one in 0% to 18%",
                    "in 49% to 83% of them and the two-band one in 1% to 14%", "the two-band one in 64% to 71%",
                    "the classical one in 36% to 56% and the two-band one in 24% to 47%",
                    "(58% to 100% against 0% to 29%)", "in 44% to 92% with n up to 500")) == []
      and "11% to 17%" in tu._ORDER_RATE and "5% to 13%" in tu._ORDER_RATE
      and missing(tu._BANDS_MEASURED, ("50% to 100%", "0% to 18%", "49% to 83%", "44% to 92%")) == []
      and "The classical order is the valid one when the variance is constant" not in inspect.getsource(tu), _dt[-600:])
_da = flat(fc.auto_arima.__doc__)
check("auto_arima's docstring: the lags by the period, the measured size and power, and the share of series without "
      "autocorrelation in which AICc selects a term, once each; the printed note has the same numbers",
      missing(_da, ("10 lags, or twice seasonal_period when that is more (v2.12.19), and never more than n/5",
                    "the robust check rejected 3.5% to 7.8% at 5%", "period 12, 24 lags: 4.0% to 7.8%",
                    "period 7, 14 lags: 3.8% to 6.0%", "32% to 98% of samples with a coefficient of 0.3 (11% to 17% with "
                    "10 lags) and in 79% to 100% with 0.5 (25% to 36%)", "lost up to 6 points of power",
                    "picked some AR or MA term in 65% to 83% of simulated series", "three or more terms in 47% to 65%, "
                    "and BIC in 7% to 13%", "with p and q up to 2, 41% to 47%, v2.12.3")) == []
      and missing(fc._AICC_RATE, ("65% to 83%", "47% to 65%", "7% to 13%")) == [], _da[-700:])
_dr = flat(fc.rolling_origin.__doc__)
check("rolling_origin's docstring says what happens to a missing regressor at the ends and between complete rows",
      missing(_dr, ("are dropped at the start and at the end of the sample (what lag_exog leaves)",
                    "a missing value between two complete rows raises ValueError")) == [], _dr[-500:])
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.19\n", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.19\n" in ir else ""
check("interpretation-rules.md has the section of v2.12.19, before v2.12.18's, with its six rules and their numbers",
      sec != "" and ir.index("## Rules added in v2.12.19\n") < ir.index("## Rules added in v2.12.18\n")
      and sec.count("\n- **") == 6
      and missing(sec, ("rejected 8.1% to 55.0% at 5%, more as n grew, and the robust one 1.5% to 6.8%",
                        "still comes in 0.8% to 6.0% of series", "in 53% of series with n = 300 (34% when that error was "
                        "also GARCH)", "it is conservative (1.5% to 3.8%)",
                        "in 11% to 17% of series (n = 200 to 2000; 5% to 13% with n = 20 to 100)",
                        "The two-band order is never the larger one",
                        "the two-band order right in 50% to 100% of them, the classical one in 0% to 18%",
                        "in 49% to 83% of them, with every kind of error", "in 44% to 92% with n up to 500",
                        "in 65.3% to 83.3% of simulations, three or more terms in 47.3% to 65.3%",
                        "BIC selected a term in 7.3% to 12.7%", "it rejected 3.5% to 7.8% at 5%",
                        "in 32.2% to 97.5% of samples (11.0% to 16.5% with the 10 lags of before)",
                        "say that the seasonal lag was not tested", "Do not delete those rows to make it run",
                        "do not add an AR, seasonal or slope component because of the classical p")) == []
      and "since v2.12.19 it goes up to twice the period (section v2.12.19)" in ir, missing(sec, ("it rejected 3.5% to 7.8% at 5%",)))
check("the three references carry the change: state-space-regimes.md (the robust statistic decides, 8% to 55% against "
      "1.5% to 6.8%), forecasting-backtesting.md (twice the period; 32% to 98% against 11% to 17%; 65% to 83%, BIC 7% "
      "to 13%) and time-series.md (the notice and the rate of 11% to 17%)",
      missing(read("econometrics/references/state-space-regimes.md"),
              ('since v2.12.19 the warning comes from `diagnostics["ljung_box_robust_p"]`',
               "it rejected 8% to 55% of simulated series with a changing variance, the robust one 1.5% to 6.8%")) == []
      and missing(read("econometrics/references/forecasting-backtesting.md"),
                  ("in 32% to 98% of samples, against 11% to 17% with 10 lags",
                   "65% to 83% with the default grid, BIC 7% to 13%")) == []
      and missing(read("econometrics/references/time-series.md"),
                  ("neither order is right by the kind of variance alone", "on series without autocorrelation, 11% to 17%",
                   "with `seasonal_period` it uses twice the period, at most n/5 lags, since v2.12.19")) == [], "")
va = read("VALIDATION.md")
_rows = {k: next((ln for ln in va.splitlines() if ln.startswith(f"| `{k}` |")), "") for k in
         ("state_space.unobserved_components", "ts_univariate.ts_identify", "forecasting.auto_arima",
          "forecasting.rolling_origin")}
check("VALIDATION.md: the four rows keep their level (A, A, B, A) and name a check of v2.12.19 in the file of the module",
      [_rows[k].split(" | ")[1] for k in _rows] == ["A", "A", "B", "A"]
      and "test_state_space.py: v2.12.19 SS-01" in _rows["state_space.unobserved_components"]
      and "test_ts_univariate.py: v2.12.19 TS-01" in _rows["ts_univariate.ts_identify"]
      and "test_forecasting.py: v2.12.19 TS-02" in _rows["forecasting.auto_arima"]
      and "test_forecasting.py: v2.12.19 FC-01" in _rows["forecasting.rolling_origin"], {k: v[:60] for k, v in _rows.items()})
_n = cl.split("**Checks:** ", 1)[1].split(" in ", 1)[0] if "**Checks:** " in cl else "?"
check("the count of checks of the newest CHANGELOG entry is the one of the README and of the marketplace",
      _n.isdigit() and f"**{_n} checks**" in read("README.md") and f"{_n} tested checks" in mk["description"], _n)
# no routing round: SKILL.md is byte for byte (line ends apart) the file of v2.12.18
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 19):
    check("SKILL.md is the file of v2.12.18 (SHA-256 with line ends normalized): the description and the routing did "
          "not change in this version", _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.19 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
