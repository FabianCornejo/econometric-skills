"""Data for the v2.12.10 reference (tools/r_reference/rd_v21210_reference.R; tests/test_causal_text_survival.py).

Writes tests/data/rd_v21210.csv with columns set, x, y:
  R1  sharp RD at 0, x uniform on (-1, 1), jump 0.5, curvature x + x^2, noise SD 0.3, n 1000
  R2  sharp RD at 0.5, x uniform on (0, 1), jump -0.3, different slopes on each side, noise SD 0.2, n 600;
      rows 10, 20 and 30 of y are missing (written empty): select_bandwidth drops non-finite pairs, and the
      R script drops the same rows
Values are rounded to 10 significant digits before writing, so both sides read the same numbers.
Run from the repository root: python tools/r_reference/make_rd_v21210_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(21210)
x1 = rng.uniform(-1, 1, 1000)
y1 = 0.5 * (x1 >= 0) + x1 + x1 ** 2 + rng.normal(0, 0.3, 1000)
x2 = rng.uniform(0, 1, 600)
y2 = -0.3 * (x2 >= 0.5) + np.where(x2 >= 0.5, 2.0, 0.5) * (x2 - 0.5) + rng.normal(0, 0.2, 600)
y2[[10, 20, 30]] = np.nan
df = pd.DataFrame({"set": ["R1"] * 1000 + ["R2"] * 600,
                   "x": np.r_[x1, x2], "y": np.r_[y1, y2]})
for c in ("x", "y"):
    df[c] = df[c].map(lambda v: float(f"{v:.10g}") if np.isfinite(v) else np.nan)
df.to_csv("tests/data/rd_v21210.csv", index=False, float_format="%.10g", lineterminator="\n")
