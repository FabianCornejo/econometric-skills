"""Tests of causal.py from v2.12.10 on (T4: tests by module; older causal tests are in test_causal_text_survival.py,
test_v2125.py and the version files).

causal.select_bandwidth with rdrobust installed: the MSE-optimal bandwidth h (mserd) against R's
rdrobust::rdbwselect, run once on the data of tests/data/rd_v21210.csv (tools/r_reference/rd_v21210_reference.R;
R 4.6.2, rdrobust 4.1.3; output in tools/r_reference/output/rd_v21210_reference.json). rdrobust is GPL-2: only its
numbers are stored. Tolerance 1e-6 relative (other software at full precision; 3e-13 measured). Without rdrobust the
comparison is skipped and the Imbens-Kalyanaraman fallback is checked by its label (test_v2501.py).

Run from the repository root:  python3 tests/test_causal.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import causal as ca  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def same(mine, theirs, tol):
    """Relative difference against R's value (the helper tools/validation_diffs.py measures)."""
    return abs(float(mine) - float(theirs)) <= tol * abs(float(theirs))


REF = json.loads((ROOT / "tools/r_reference/output/rd_v21210_reference.json").read_text(encoding="utf-8"))
DAT = pd.read_csv(ROOT / "tests/data/rd_v21210.csv")
HAS_RD = importlib.util.find_spec("rdrobust") is not None
if not HAS_RD:
    print("SKIP select_bandwidth against R: rdrobust is not installed (optional extra 'rd')")
else:
    for s_, cut in (("R1", 0.0), ("R2", 0.5)):
        d = DAT[DAT.set == s_]
        h, how = ca.select_bandwidth(d.y.to_numpy(), d.x.to_numpy(), cutoff=cut)
        check(f"{s_}: select_bandwidth h (mserd) equals R's rdrobust::rdbwselect (n {REF[s_]['n']}"
              f"{', missing y dropped' if s_ == 'R2' else ''})",
              how == "rdrobust mserd" and same(h, REF[s_]["h"], 1e-6) and REF[s_]["cutoff"] == cut,
              (h, REF[s_]["h"], how))
    d = DAT[DAT.set == "R1"]
    h0, _ = ca.select_bandwidth(d.y.to_numpy(), d.x.to_numpy(), cutoff=0.0)
    h1, _ = ca.select_bandwidth(d.y.to_numpy() * 1000 + 7, d.x.to_numpy(), cutoff=0.0)
    h2, _ = ca.select_bandwidth(d.y.to_numpy(), d.x.to_numpy() * 10 + 3, cutoff=3.0)
    check("select_bandwidth: h does not change with the units of y and moves with x's units (x10 and shifted, "
          "cutoff shifted with it: h x 10)", abs(h1 / h0 - 1) < 1e-8 and abs(h2 / (10 * h0) - 1) < 1e-8, (h0, h1, h2))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if sum(results) == len(results) else 1)
