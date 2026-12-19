"""v2.12.2: regressions and documentation checks. The tests of the functions are in tests/test_volatility.py
(the robust test of no autocorrelation of stylized_facts, sign_bias_test, news_impact).

Here: the warning about a bound in estimation.emm and estimation.indirect_inference no longer quotes a standard
error that the result does not report (review r1 of v2.12.1, S3-8), and the version, CHANGELOG, rules and
references of v2.12.2.

Run from the repository root:  python3 tests/test_v2122.py
"""
import contextlib
import io
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402

import estimation as est  # noqa: E402
import reporting  # noqa: E402
import volatility as vol  # noqa: E402
from reporting import _finding  # noqa: E402

ok = []
LOG2PI = float(np.log(2 * np.pi))


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **kw)


def has(fit, text, level=None):
    return any(text in w["message"] and (level is None or w["level"] == level) for w in fit["warnings"])


# ================================================================ 1. a bound warning never quotes an SE that is NaN
def ll_ar3(th, y):
    u = y[3:] - th[0] * y[2:-1] - th[1] * y[1:-2] - th[2] * y[:-3]
    return -0.5 * LOG2PI - np.log(th[3]) - 0.5 * u ** 2 / th[3] ** 2


sim_ma = lambda r, e: r[1] * (e[1:] + r[0] * e[:-1])                              # noqa: E731
acv = lambda v: np.array([np.mean(v * v), np.mean(v[1:] * v[:-1]), np.mean(v[2:] * v[:-2])])   # noqa: E731
# the MA(1) and its non-invertible twin fit equally (designs of tests/test_estimation_simulated_edges.py), so the
# standard errors are erased; the bound of psi is 0.02 beyond the best answer, well within the SE it had before
# being erased. In v2.12.1 both functions then said "at or within one SE of its ... bound" with an SE of NaN.
rng = np.random.default_rng(17)
y_m = sim_ma([0.5, 1.0], rng.standard_normal(1001))
e_m = rng.standard_normal(20001)
f_e = quiet(est.emm, sim_ma, e_m, y_m, ll_ar3, [0.4, 1.1], theta0=[0.4, -0.2, 0.1, 1.0], names=["psi", "sigma"],
            bounds=[(-5, 2.05), (1e-6, None)], starts=[[2.5, 0.4], [0.3, 1.0]])
check("emm, two answers that fit equally and a bound 0.02 beyond the best one (psi = 2.03, bound 2.05): the "
      "standard errors are NaN and no finding says 'one SE'",
      has(f_e, "ended at different parameters", "warning") and bool(f_e["table"]["se"].isna().all())
      and 2.0 < f_e["params"]["psi"] < 2.05 and not has(f_e, "one SE") and not has(f_e, "bound 2.05"),
      (f_e["params"].to_dict(), [w["message"][:80] for w in f_e["warnings"]]))
y_t = sim_ma([0.5, 1.0], np.random.default_rng(73).standard_normal(1001))
sh_t = [np.random.default_rng(7300 + i).standard_normal(1001) for i in range(10)]
cs_t = [np.random.default_rng(7400 + i).standard_normal(1001) for i in range(100)]
f_i = quiet(est.indirect_inference, sim_ma, sh_t, y_t, acv, [0.4, 1.0], cov_shocks=cs_t, names=["psi", "sigma"],
            bounds=[(0.48, 5), (1e-6, None)], starts=[[2.2, 0.45]])
check("indirect_inference, the same with its own design (psi = 0.50, bound 0.48): NaN standard errors and no finding "
      "that says 'one SE'",
      has(f_i, "ended at different parameters", "warning") and bool(f_i["table"]["se"].isna().all())
      and 0.48 < f_i["params"]["psi"] < 0.52 and not has(f_i, "one SE") and not has(f_i, "bound 0.48"),
      (f_i["params"].to_dict(), [w["message"][:80] for w in f_i["warnings"]]))
f_ok = quiet(est.emm, sim_ma, e_m, y_m, ll_ar3, [0.4, 1.1], theta0=[0.4, -0.2, 0.1, 1.0], names=["psi", "sigma"],
             bounds=[(-0.99, 0.50), (1e-6, None)], starts=[[0.3, 1.0]])
check("emm with finite standard errors keeps the warning: psi within one SE of its upper bound 0.5 says 'at or "
      "within one SE of its upper bound'",
      bool(np.isfinite(f_ok["table"]["se"]).all()) and has(f_ok, "is at or within one SE of its upper bound 0.5", "warning"),
      (f_ok["table"], [w["message"][:80] for w in f_ok["warnings"]]))
nm, nan2 = ["a", "b"], np.array([np.nan, np.nan])
lo2, hi2 = np.array([0.0, -np.inf]), np.array([1.0, np.inf])
on = est._bound_findings(nm, np.array([0.0, 3.0]), nan2, lo2, hi2, _finding)
off = est._bound_findings(nm, np.array([0.02, 3.0]), nan2, lo2, hi2, _finding)
fin = est._bound_findings(nm, np.array([0.02, 3.0]), np.array([0.05, 1.0]), lo2, hi2, _finding)
check("_bound_findings without standard errors: an estimate on the bound itself is 'at its lower bound' (no 'one "
      "SE'); 0.02 away there is no finding; with an SE of 0.05 the same estimate is 'at or within one SE of'",
      len(on) == 1 and "a = 0 is at its lower bound 0" in on[0]["message"] and "one SE" not in on[0]["message"]
      and off == [] and len(fin) == 1 and "is at or within one SE of its lower bound 0" in fin[0]["message"],
      (on, off, fin))

# ================================================================ 2. version, CHANGELOG, counts, rules, references
read = lambda f: (ROOT / f).read_text(encoding="utf-8")  # noqa: E731
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.12.2 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)]
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.2 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.2 entry comes before "
      "v2.12.1", vt(reporting.SKILL_VERSION) >= (2, 12, 2) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.1 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("the entry gives its count of checks and files; README and marketplace give the same number, at least it",
      bool(n_mk and n_rd and n_ch) and "PLACEHOLDER" not in e and int(n_mk.group(1)) == int(n_rd.group(1))
      and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5258
      and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)) >= 98
      and "`test_volatility.py`" in e and "`test_v2122.py`" in e,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.groups()))
flat = lambda t: " ".join(t.split())  # noqa: E731
doc_sf, doc_sb, doc_gf = flat(vol.stylized_facts.__doc__), flat(vol.sign_bias_test.__doc__), flat(vol.garch_fit.__doc__)
rules = read("econometrics/references/interpretation-rules.md")
# v2.12.20: the heading of v2.12.20 starts with "## Rules added in v2.12.2"; find the whole line
j = rules.index("## Rules added in v2.12.2\n") if "## Rules added in v2.12.2\n" in rules else 0
k = rules.find("\n## ", j + 4)
r22 = rules[j:k if k > 0 else len(rules)] if j else ""
ref = read("econometrics/references/volatility.md")
val = read("VALIDATION.md")
check("the entry, the docstrings, the rules and volatility.md state the same measured numbers: the robust test 3.3% "
      "to 7.8% and the classical 10% to 97%; the sign-bias joint test 3.1% to 4.7% against 9.0% to 13.4%, and 53% "
      "to 100% on demeaned returns; the LR 6.2%, 7.8%, 13.6% under skewness and 6.8%, 4.8%, 5.0% with the skewed t",
      all(t in e for t in ("3.3% to 7.8%", "10% to 97%", "3.1% to 4.7%", "9.0% to 13.4%", "53% to 100%",
                           "6.2%, 7.8%, 13.6%", "6.8%, 4.8%, 5.0%", "7% to 17%", "0.2% to 3.4%", "84% to 100%"))
      and all(t in doc_sf for t in ("3.3% to 7.8%", "10% to 97%", "16% to 23%"))
      and all(t in doc_sb for t in ("3.1% to 4.7%", "9.0% to 13.4%", "53% to 100%", "85% to 100%"))
      and all(t in doc_gf for t in ("6.2%, 7.8% and 13.6%", "6.8%, 4.8% and 5.0%", "0.2% to 3.4%", "84% to 100%"))
      and all(t in r22 for t in ("3.3% to 7.8%", "10% to 97%", "53% to 100%", "6%, 8% and 14%", "7%, 5% and 5%"))
      and all(t in ref for t in ("3.3% to 7.8%", "53% to 100%", "6%, 8% and 14%")))
check("after the reviews: the limit of the robust test (up to 100%; 0% to 8.0% without the caution in 220 cells; the "
      "two triggers 0.15 and 0.75) is in the entry, the docstring and the rules, and volatility.md names both "
      "triggers; the entry and the docstring give the LR with normal innovations of the delivered code (7.2%, 4.2%, "
      "3.4%) and say where 8.1%, 6.0%, 5.1% come from; the news-impact rule names the EGARCH start",
      all("0% to 8.0%" in t and "0.15" in t and "220 cells" in t and "up to 100%" in t for t in (e, doc_sf, r22))
      and all("7% to 46%" in t and "3% to 6%" in t for t in (e, doc_sf, r22))
      and "zero_share > 0.75" in e and "zero_share > 0.75" in doc_sf and "more than 75% of the values" in r22
      and "above 0.15" in ref and "more than 75% of the values are zero" in ref and "caution" in ref
      and "7.2%, 4.2%, 3.4%" in e and "in v2.12.1 over the samples where its LR was available" in e
      and "7.2%, 4.2% and 3.4%" in doc_gf and "in v2.12.1" in doc_gf
      and "every row tests γ = 0" in r22 and "variance at the mean log-variance" in r22
      and "variance at the mean log-variance" in flat(vol.news_impact.__doc__)
      and "every row tests γ = 0" in flat(vol.news_impact.__doc__)
      and "can absorb the skewness" in r22 and "single extreme outlier" in r22 and "tstests" in e and "tstests" in val)
doc_ni = flat(vol.news_impact.__doc__)
check("after the second review: no text sends from the caution to the classical row (the entry, the docstring, the "
      "rules and volatility.md say that a rejection under the caution needs confirmation and that the caution never "
      "sends to the classical row; 'neither test holds its level' and 'is the one that holds its level' are gone); "
      "the texts of news_impact say that an EGARCH has the same p in every row and that the LR is the one of a "
      "'garch' fit; the entry records the second review and the letter case of dist",
      all("needs confirmation" in t and "ever sends to the classical row" in t.replace("Never move", "never sends")
          for t in (e, doc_sf, ref))
      and "needs confirmation" in r22 and "Never move to the classical row because of the caution" in r22
      and not any(bad in t for t in (e, doc_sf, r22, ref, val)
                  for bad in ("neither test holds its level", "is the one that holds its level",
                              "the classical row is the valid one", "read the classical row if", "is conservative. The note"))
      and all("same p" in t for t in (e, doc_ni, r22))
      and "asymmetry_lr of a 'garch' fit" in doc_ni and "`asymmetry_lr` of a 'garch' fit" in e
      and "`asymmetry_lr` of a `'garch'` fit" in r22 and "may not be finite" in doc_ni
      and "**Second review**" in e and "stored in lower case" in e and "holds its level." in e and "holds its level." in doc_sf)
check("interpretation rules: the v2.12.2 section with its six rules, after the v2.12.1 section",
      j > rules.index("## Rules added in v2.12.1") and all(t in r22 for t in (
          "Autocorrelation of returns is read from the robust row",
          "The sign-bias test is for the residuals of a fitted model, and its verdict is the joint test",
          "Skewed residuals: refit with the skewed t", "The recommended model is a fitted model",
          "A news-impact ratio comes with its interval and its starting point",
          "A bound warning with no standard error")))
check("the rule from the notebook validation of v2.12.1 (finding A): every number quoted for the recommended model "
      "is printed by that model's fit, and a neighbouring fit's numbers are not its own",
      "is fitted in the script" in r22 and "persistence, half-life" in r22 and "neighbouring fit" in r22)
skill = read("econometrics/SKILL.md")
check("volatility.md names the robust row, news_impact, the two starts and the skewed t; the module docstring lists "
      "news_impact; SKILL.md is not changed by this version (no mention of news_impact or of the robust row)",
      all(t in ref for t in ("`ljung_box_robust`", "`volatility.news_impact(fit)`", "two starts", '`dist="skewt"`',
                             "`std_resid_skew`"))
      and "news_impact(fit)" in vol.__doc__ and "news_impact" not in skill and "robust Ljung-Box" not in skill)
check("VALIDATION.md: news_impact and sign_bias_test are level A rows that cite tests/test_volatility.py",
      all(re.search(r"\| `volatility\." + f_ + r"` \| A \|[^\n]*test_volatility\.py: ", val)
          for f_ in ("news_impact", "sign_bias_test")))
check("the stored series of the R reference: 300 values with 6 decimals, cited in VALIDATION.md",
      len(np.loadtxt(ROOT / "tests" / "data" / "v2122_testcorr_x.csv")) == 300 and "tests/data/v2122_testcorr_x.csv" in val)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
