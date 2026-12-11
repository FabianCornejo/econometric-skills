"""Data for the v2.12.6 reference (tools/r_reference/dependence_v2126_reference.R; tests/test_dependence.py and
tests/test_backtest.py).

Writes tests/data/dependence_v2126.csv with columns set, t, x, y (y empty for the single-series sets):
  S1  iid normal, n 300                          (long-run variance of returns, Sharpe SE, block length)
  S2  AR(1) 0.3 plus 0.0004 drift, n 500
  S3  AR(1) 0.8, n 400
  S4  GARCH(1,1)-t(5) (omega 0.05, alpha 0.08, beta 0.9), n 1000
  S5  AR(1) 0.6, n 60 (short)
  K1  two independent AR(1) 0.8 series, n 300   (Kendall tau and its p under serial dependence)
  K2  two independent iid series, n 40          (exact i.i.d. p, ratio below 1)
  K3  AR(1) 0.5 pair with innovations correlated 0.3, n 500
Added after review r1 (each from its own generator, so the sets above are unchanged):
  S6  MA(1) theta -0.97, n 250 (seed 1: sigma2 <= 0 in the Politis-White rule; np::b.star squares it)
  S7  AR(1) 0.15, n 300 (seed 113: the critical value 1.96 and 2 give different blocks, 3.02 and 2.76)
  K4  two independent iid series, n 50 (R's cor.test uses the normal p at n = 50; exact only below 50)
Seeds found by claude/scripts/v2126/busca_sementes_r2.py of the development repository.
Values are rounded to 10 significant digits before writing, so both sides read the same numbers.
Run from the repository root: python tools/r_reference/make_dependence_v2126_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2126)


def ar(phi, n, e=None):
    e = rng.normal(size=n + 200) if e is None else e
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:]


def garch_t(n):
    om, a, b, nu = 0.05, 0.08, 0.90, 5.0
    z = rng.standard_t(nu, size=n + 500) / np.sqrt(nu / (nu - 2))
    h = om / (1 - a - b)
    x = np.empty(n + 500)
    for t in range(n + 500):
        x[t] = np.sqrt(h) * z[t]
        h = om + a * x[t] ** 2 + b * h
    return x[500:]


rows = []


def add(name, x, y=None):
    x = np.asarray(x, float)
    rows.append(pd.DataFrame({"set": name, "t": np.arange(len(x)), "x": x,
                              "y": np.nan if y is None else np.asarray(y, float)}))


add("S1", 0.01 * rng.normal(size=300) + 0.0005)
add("S2", 0.01 * ar(0.3, 500) + 0.0004)
add("S3", ar(0.8, 400))
add("S4", 0.01 * garch_t(1000) + 0.0003)
add("S5", ar(0.6, 60) + 0.1)
add("K1", ar(0.8, 300), ar(0.8, 300))
add("K2", rng.normal(size=40), rng.normal(size=40))
e1, e2 = rng.normal(size=700), rng.normal(size=700)
add("K3", ar(0.5, 500, e1), ar(0.5, 500, 0.3 * e1 + np.sqrt(1 - 0.09) * e2))
e6 = np.random.default_rng(1).normal(size=251)
add("S6", 0.01 * (e6[1:] - 0.97 * e6[:-1]))
g7 = np.random.default_rng(113)
e7 = g7.normal(size=500)
x7 = np.zeros(500)
for t in range(1, 500):
    x7[t] = 0.15 * x7[t - 1] + e7[t]
add("S7", 0.01 * x7[200:])
g4 = np.random.default_rng(50)
add("K4", g4.normal(size=50), g4.normal(size=50))
df = pd.concat(rows, ignore_index=True)
for c in ("x", "y"):
    df[c] = df[c].map(lambda v: float(f"{v:.10g}") if np.isfinite(v) else np.nan)
df.to_csv("tests/data/dependence_v2126.csv", index=False, lineterminator="\n")
print(len(df), "rows written to tests/data/dependence_v2126.csv")
