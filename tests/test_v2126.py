"""v2.12.6: inference under serial dependence in backtest and dependence (regressions and documentation).

Before v2.12.6 `backtest.performance` reported `Sharpe_t_stat` = Sharpe * sqrt(years), the i.i.d. t, which rejected
10% to 13% at 5% with AR(1) returns of 0.2 and about half the time with 0.8; `bootstrap_sharpe_ci` used a fixed
block of 20 (90% to 91% coverage at 95% with one year of i.i.d. daily returns) and raised numpy's "high <= 0" below
20 returns; `rank_correlations` reported scipy's i.i.d. `kendall_p` (12% to 35% rejections with two independent
persistent series); `mi_permutation_test` shuffled y. The tests of the functions themselves, with the references
(R sandwich and np, closed forms), are in tests/test_backtest.py and tests/test_dependence.py (T4); this file keeps
the regressions of the old keys and the checks of the documentation, the CHANGELOG and the version.

Run from the repository root:  python3 tests/test_v2126.py
"""
import ast
import inspect
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import backtest as bt  # noqa: E402
import dependence as dp  # noqa: E402
import inference as inf  # noqa: E402
import reporting  # noqa: E402

warnings.simplefilter("ignore")
ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{info}]"))


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


g = np.random.default_rng(2126)
r = pd.Series(0.01 * g.normal(size=300) + 0.0004)

# ================================================================ 1. the documented index of performance
src = inspect.getsource(bt.performance)
blk = src[src.index("Returns a pd.Series"):src.index("Example (r = the result)")]
lst = ast.literal_eval(re.search(r"(\[\"observations\".*?\])", blk, flags=re.S).group(1))
p0 = bt.performance(r)
p1 = bt.performance(r, turnover=pd.Series(0.1, index=r.index))
check("performance: the index written in the block is the result's, in order; ann_turnover only with turnover=",
      list(p0.index) == lst and list(p1.index) == lst + ["ann_turnover"], (list(p0.index), lst))
used_keys = ast.literal_eval(re.search(r'attrs\["used"\]\s+dict, keys (\[.*?\])', blk, flags=re.S).group(1))
check("performance: attrs['used'] keys and attrs['warnings'] as the block says",
      list(p0.attrs["used"]) == used_keys and isinstance(p0.attrs["warnings"], list)
      and set(p0.attrs) == {"used", "warnings"}, p0.attrs)
check("performance: the block's Example runs", np.isfinite(p0["Sharpe"]) and np.isfinite(p0["Sharpe_t_HAC"]))
check("performance: no Sharpe_t_stat in any state (empty, short, normal)",
      all("Sharpe_t_stat" not in bt.performance(s_).index for s_ in (r.iloc[:0], r.iloc[:5], r)))
check("performance of an empty series: still an empty Series (as before)", bt.performance(r.iloc[:0]).empty)

# ================================================================ 2. old keys are gone, so old scripts fail loudly
check("rank_correlations: kendall_p is gone (KeyError for an old script), kendall_p_hac is there",
      "kendall_p" not in dp.rank_correlations(pd.DataFrame({"a": r, "b": r[::-1].to_numpy()}), show=False).columns)
check("no function of the skill still writes Sharpe_t_stat or the key kendall_p",
      not any("Sharpe_t_stat\"" in (ROOT / "econometrics/scripts" / f).read_text(encoding="utf-8")
              or "\"kendall_p\":" in (ROOT / "econometrics/scripts" / f).read_text(encoding="utf-8")
              for f in ("backtest.py", "dependence.py")))

# ================================================================ 3. documentation
fb = read("econometrics/references/forecasting-backtesting.md")
dc = read("econometrics/references/dependence-copulas.md")
check("forecasting-backtesting.md: the Sharpe SE formula carries its condition and points to the HAC numbers",
      "With i.i.d. normal returns the annualized Sharpe has a standard error" in fb and "Sharpe_t_HAC" in fb
      and "never Sharpe·√years" in fb)
check("dependence-copulas.md: kendall_p_hac and the circular scheme; the old advice of block permutations is gone",
      "kendall_p_hac" in dc and 'scheme="circular"' in dc and "or block permutations" not in dc)
ir = read("econometrics/references/interpretation-rules.md")
m = re.search(r"^## Rules added in v2\.12\.6.*?(?=^## |\Z)", ir, flags=re.S | re.M)
sec = m.group(0) if m else ""
check("interpretation-rules.md: a v2.12.6 section after v2.12.5, every rule filled",
      ir.find("## Rules added in v2.12.5") < ir.find("## Rules added in v2.12.6")
      and all(t in sec for t in ("A Sharpe ratio is tested with the serial dependence", "Kendall's p reads the rows as time",
                                 "Two intervals for a Sharpe ratio", "The mutual-information test keeps"))
      and "_RULE" not in sec, sec[:200])
flat = lambda t_: " ".join(t_.split())  # noqa: E731
check("the docstrings carry the measured numbers the rules quote",
      "10% to 13% at 5%, this one 4% to 7%" in flat(bt.performance.__doc__)
      and "about 5% to 7% from n = 250" in flat(dp.rank_correlations.__doc__)
      and "SERIAL_PRODUCT_MIN" not in inf.correlation_test.__doc__ and "lag1" in inf.correlation_test.__doc__)

# ================================================================ 4. version and CHANGELOG
ch = read("CHANGELOG.md")
i = ch.find("## v2.12.6 — ")
e = ch[i:ch.index("\n## v", i + 4)] if i >= 0 else ""
# v2.12.7: the entry is found by its title, not as the first one (a test that fixes "the latest version" breaks in the
# next release; lesson of v2.6.8)
check("CHANGELOG: a v2.12.6 entry, with the measured failures, the R reference, the decisions and the levels",
      i >= 0 and all(t in e for t in (
          "Sharpe_t_HAC", "kendall_p_hac", 'scheme="circular"', "sandwich 3.1.3", "np 0.80.3", "b.star",
          "optimal_block_length", "D6", "**`SKILL.md`** unchanged", "Levels in `VALIDATION.md` after this release",
          "C → A", "D → A", "D → B", "D → C")) and "PENDENTE" not in e, e[:200])
vt = lambda v: tuple(int(x_) for x_ in v.split("."))  # noqa: E731
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
check("version 2.12.6 or later in reporting.SKILL_VERSION, equal to the marketplace's",
      vt(reporting.SKILL_VERSION) >= (2, 12, 6) and mk["version"] == reporting.SKILL_VERSION, reporting.SKILL_VERSION)
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("the entry gives its count of checks and files; README and marketplace give the same number, at least it",
      bool(n_mk and n_rd and n_ch) and int(n_mk.group(1)) == int(n_rd.group(1))
      and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5541
      and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)) >= 103 and "`test_v2126.py`" in e)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
