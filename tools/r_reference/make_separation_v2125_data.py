"""Data for the v2.12.5 separation reference (tools/r_reference/separation_v2125_reference.R; tests/test_v2125.py).

Writes tests/data/separation_v2125.csv: one row per unit, column `set` names the data set, `d` the treatment.
Sets and the formula each is fitted with (the same in the R script and in the test):
  A  d ~ x1               complete separation, d = 1{x1 > 0.1}, n 40
  B  d ~ x1 + z           quasi-complete: z = 1 implies d = 1, n 60
  C  d ~ x1 + x2          no separation, mild selection, n 80
  D  d ~ x1               no separation, strong selection (slope 3), n 200
  E  d ~ x1 + x2 + x3     no separation, rare treatment: a fitted score within 1e-8 of 0 (searched seed), n 200
  F  d ~ b1 + b2 + b3     three rare binaries, n 30: separated (first seed with separation)
  H  d ~ b1 + b2 + b3     same design, not separated (first seed without)
  G  d ~ x1 + z           set B with x1 * 1e6 + 1e9 and z * 1e-6 (same column space)
Run from the repository root: python tools/r_reference/make_separation_v2125_data.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "econometrics/scripts")
import causal  # noqa: E402

FORMULAS = {"A": "d ~ x1", "B": "d ~ x1 + z", "C": "d ~ x1 + x2", "D": "d ~ x1", "E": "d ~ x1 + x2 + x3",
            "F": "d ~ b1 + b2 + b3", "H": "d ~ b1 + b2 + b3", "G": "d ~ x1 + z"}


def frame(name, **cols):
    df = pd.DataFrame(cols)
    df.insert(0, "set", name)
    return df


def sep_of(df, cols):
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])
    return causal._separation(X, df["d"].to_numpy())["separated"]


rng = np.random.default_rng(2125)
x = rng.normal(size=40)
A = frame("A", d=(x > 0.1).astype(int), x1=x)
x = rng.normal(size=60); z = rng.integers(0, 2, 60)
B = frame("B", d=np.where(z == 1, 1, rng.random(60) < 0.3).astype(int), x1=x, z=z)
X = rng.normal(size=(80, 2))
C = frame("C", d=(rng.random(80) < 1 / (1 + np.exp(-(0.5 * X[:, 0] - 0.5 * X[:, 1])))).astype(int), x1=X[:, 0], x2=X[:, 1])
x = rng.normal(size=200)
D = frame("D", d=(rng.random(200) < 1 / (1 + np.exp(-3 * x))).astype(int), x1=x)
r = np.random.default_rng(294)                       # first seed of busca: converged, score 2.4e-10 from 0, no separation
X = r.normal(size=(200, 3))
E = frame("E", d=(r.random(200) < 1 / (1 + np.exp(-(-3.6 + 0.8 * X[:, 0])))).astype(int), x1=X[:, 0], x2=X[:, 1], x3=X[:, 2])
found = {}
for seed in range(1000):
    r = np.random.default_rng(10_000 + seed)
    Bm = (r.random((30, 3)) < 0.25).astype(int)
    d = (r.random(30) < 1 / (1 + np.exp(-(-0.5 + Bm.sum(1))))).astype(int)
    if d.min() == d.max() or (Bm.std(0) == 0).any():
        continue
    df = frame("?", d=d, b1=Bm[:, 0], b2=Bm[:, 1], b3=Bm[:, 2])
    s = sep_of(df, ["b1", "b2", "b3"])
    key = "F" if s else "H"
    if key not in found:
        df["set"] = key
        found[key] = df
        print(f"{key}: seed {10_000 + seed}, separated {s}, treated {d.sum()} of 30")
    if len(found) == 2:
        break
G = B.copy(); G["set"] = "G"; G["x1"] = G["x1"] * 1e6 + 1e9; G["z"] = G["z"] * 1e-6
out = pd.concat([A, B, C, D, E, found["F"], found["H"], G], ignore_index=True)
cols = ["set", "d", "x1", "x2", "x3", "z", "b1", "b2", "b3"]
out = out.reindex(columns=cols)
Path("tests/data").mkdir(exist_ok=True)
out.to_csv("tests/data/separation_v2125.csv", index=False, float_format="%.17g", lineterminator="\n")
for k in FORMULAS:
    sub = out[out["set"] == k]
    rhs = FORMULAS[k].split("~")[1].replace(" ", "").split("+")
    print(k, len(sub), "separated:", sep_of(sub, rhs))
