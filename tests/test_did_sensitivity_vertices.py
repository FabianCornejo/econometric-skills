"""
did_sensitivity: the dual vertices of the eta program, enumerated in batches (v2.11.3).

Until v2.11.2 _dual_vertices solved every subset of rows in a Python loop: with 4 pre and 10 post periods, 184,756
subsets and 2.4 s for each (s, sign, Mbar), so one honest_did call with one Mbar took 110 s. The subsets are now
solved in stacked batches with the same arithmetic. With 11 post periods or more there are too many subsets, as
before, and each eta is a linear program; "used" now says which solver ran.

References, none of them the batched code: the definition of a vertex checked on each one returned; the enumeration
written here as a loop over subsets; and, by duality, the optimum of the linear program solved by HiGHS, which must
equal the largest v'y over the vertices.

Run from the repository root:  python3 tests/test_did_sensitivity_vertices.py
Needs: numpy, scipy.
"""
import sys
import time
import warnings
from itertools import combinations
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
import numpy as np

import did_sensitivity as ds

warnings.simplefilter("ignore")
ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


def setup(K, T, Mbar, s, pos, seed, l_vec=None):
    """X (the rows used) and sd of one eta program of honest_did, built with its own helpers."""
    rng = np.random.default_rng(seed)
    A0 = rng.normal(size=(K + T, K + T))
    sig = A0 @ A0.T / (K + T) * 0.01 + np.diag(np.full(K + T, 0.005))
    A = ds._A_rm(K, T, Mbar, s, pos)
    rows = np.nonzero((A[:, K:] != 0).any(axis=1))[0]
    X = (A[:, K:] @ np.linalg.inv(ds._gamma(ds._lvec(l_vec, T))))[:, 1:]
    sR = (A @ sig @ A.T)[np.ix_(rows, rows)]
    return X[rows], np.sqrt(np.diag(sR)), sR


def loop_vertices(X, sd):
    """Basic feasible solutions of {lam >= 0, sd'lam = 1, X'lam = 0}, one subset of k+1 rows at a time."""
    Mr, k = X.shape
    W = np.column_stack([sd, X])
    rhs = np.r_[1.0, np.zeros(k)]
    found = []
    for S in combinations(range(Mr), k + 1):
        B = W[list(S)].T
        if abs(np.linalg.det(B)) < 1e-12 * np.prod(np.linalg.norm(B, axis=0)):
            continue
        lam = np.linalg.solve(B, rhs)
        if np.all(lam >= -1e-12):
            v = np.zeros(Mr)
            v[list(S)] = np.clip(lam, 0, None)
            found.append(v)
    return np.unique(np.round(np.array(found), 14), axis=0)


cases = [(K, T, Mbar, s, pos, lv) for K, T in ((2, 2), (3, 3), (4, 4), (2, 6), (4, 6), (3, 7))
         for Mbar in (0.5, 2.0) for s in range(-(K - 1), 1) for pos in (True, False) for lv in (None, "average")]
bad_def, bad_set, bad_lp, n_vert = [], [], [], 0
rng = np.random.default_rng(42)
for j, (K, T, Mbar, s, pos, lv) in enumerate(cases):
    X, sd, sR = setup(K, T, Mbar, s, pos, seed=100 * K + T, l_vec=lv)
    V = ds._dual_vertices(X, sd)
    n_vert += len(V)
    # the definition: non-negative, sd'v = 1, X'v = 0, at most k + 1 rows in use
    if not (np.all(V >= 0) and np.allclose(V @ sd, 1, atol=1e-9) and np.allclose(V @ X, 0, atol=1e-9)
            and np.all((V > 0).sum(1) <= X.shape[1] + 1)):
        bad_def.append((K, T, Mbar, s, pos, lv))
    ref = loop_vertices(X, sd)
    if V.shape != ref.shape or not np.array_equal(V, ref):
        bad_set.append((K, T, Mbar, s, pos, lv, V.shape, ref.shape))
    if j % 3 == 0:                                       # duality: max over the vertices = the LP's optimum
        y = rng.multivariate_normal(np.zeros(len(sd)), sR)
        eta_v, _, _ = ds._eta_lp(y, X, sd, V)
        eta_lp, _, ok_lp = ds._eta_lp(y, X, sd)
        if not (ok_lp and abs(eta_v - eta_lp) < 1e-7 * max(1.0, abs(eta_lp))):
            bad_lp.append((K, T, Mbar, s, pos, lv, eta_v, eta_lp))
check(f"every vertex returned is one: non-negative, sd'v = 1, X'v = 0, at most k + 1 rows in use ({len(cases)} "
      f"programs of honest_did, {n_vert} vertices)", not bad_def, bad_def[:3])
check("the vertices are exactly those of the enumeration written here as a loop over subsets (same array)",
      not bad_set, bad_set[:3])
check("duality: the largest v'y over the vertices equals the optimum of the linear program solved by HiGHS (1e-7), "
      f"on a random y for one program in three ({len(cases[::3])})", not bad_lp, bad_lp[:3])

X, sd, _ = setup(3, 7, 1.0, -1, True, seed=5)
full = ds._dual_vertices(X, sd)
old_batch = ds._SUBSET_BATCH
out = {}
for b in (1, 7, comb(X.shape[0], X.shape[1] + 1) - 1, comb(X.shape[0], X.shape[1] + 1)):
    ds._SUBSET_BATCH = b
    out[b] = ds._dual_vertices(X, sd)
ds._SUBSET_BATCH = old_batch
check(f"the batch size does not matter: batches of 1, 7, all subsets but one and all {comb(X.shape[0], X.shape[1] + 1)} "
      "give the same array as the default", all(np.array_equal(v, full) for v in out.values()),
      {b: v.shape for b, v in out.items()})
old_max = ds._MAX_SUBSETS
ds._MAX_SUBSETS = comb(X.shape[0], X.shape[1] + 1) - 1
none = ds._dual_vertices(X, sd)
ds._MAX_SUBSETS = comb(X.shape[0], X.shape[1] + 1)
some = ds._dual_vertices(X, sd)
ds._MAX_SUBSETS = old_max
check("the cap on the number of subsets, both sides: one subset over it -> None (each eta is then a linear program); "
      "exactly at it -> the vertices", none is None and np.array_equal(some, full))
Xd = np.column_stack([np.ones(4), np.ones(4)])           # every 3 x 3 system singular: no vertex
check("a program whose every subset is singular gives None, not an error", ds._dual_vertices(Xd, np.ones(4)) is None)

X10, sd10, _ = setup(4, 10, 1.0, 0, True, seed=1)
t0 = time.perf_counter()
V10 = ds._dual_vertices(X10, sd10)
dt = time.perf_counter() - t0
check(f"4 pre and 10 post periods: the {comb(20, 10)} subsets are enumerated in under 2 s (0.5 s measured; the loop "
      "took 2.4 s) and give vertices that meet the definition",
      dt < 2.0 and V10 is not None and np.all(V10 >= 0) and np.allclose(V10 @ sd10, 1, atol=1e-9)
      and np.allclose(V10 @ X10, 0, atol=1e-8), (dt, None if V10 is None else V10.shape))

sides = {(4, 10): "vertices", (4, 11): "lp", (1, 10): "vertices", (1, 11): "lp", (8, 2): "vertices", (2, 12): "lp"}
got = {kt: ds._eta_solver(kt[0], kt[1], "relative_magnitude") for kt in sides}
check("_eta_solver: vertices up to 10 post periods and linear programs from 11 on, whatever the number of pre "
      "periods (comb(20, 10) = 184,756 against comb(22, 11) = 705,432 and the cap of 200,000)", got == sides, got)
check("_eta_solver: None under smoothness and with one post period",
      ds._eta_solver(4, 6, "smoothness") is None and ds._eta_solver(4, 1, "relative_magnitude") is None)

K, T = 4, 8
rng8 = np.random.default_rng(T)
b8 = np.r_[rng8.normal(scale=0.05, size=K), 0.5 + 0.05 * np.arange(T)]
t0 = time.perf_counter()
h = ds.honest_did(b8, np.diag(np.full(K + T, 0.01)), K, T, restriction="relative_magnitude", M=[1.0], show=False)
dt = time.perf_counter() - t0
row = h["table"].iloc[-1]
check("honest_did, 4 pre and 8 post periods, Mbar = 1: the robust CI and the breakdown value of v2.11.2 "
      "([0.162162, 0.834835], 1.671875), used['eta_solver'] = 'vertices', no notice about linear programs, "
      "under 8 s (1.4 s measured; 8.9 s before)",
      abs(row["lb"] - 0.162162) < 5e-7 and abs(row["ub"] - 0.834835) < 5e-7 and h["breakdown"]["value"] == 1.671875
      and h["used"]["eta_solver"] == "vertices" and not any("linear program" in w["message"] for w in h["warnings"])
      and dt < 8.0, (row["lb"], row["ub"], h["breakdown"]["value"], dt))
hs = ds.honest_did(b8, np.diag(np.full(K + T, 0.01)), K, T, restriction="smoothness", M=[0.05], show=False)
check("honest_did under smoothness: used['eta_solver'] is None", hs["used"]["eta_solver"] is None, hs["used"])

rng2 = np.random.default_rng(3)
b2 = np.r_[rng2.normal(scale=0.05, size=2), 0.5, 0.6]
by = {}
for cap in (old_max, 1):                                 # 1: no program can be enumerated, every eta is an LP
    ds._MAX_SUBSETS = cap
    try:
        by[cap] = ds.honest_did(b2, np.diag(np.full(4, 0.01)), 2, 2, M=[0.5, 1.0], sims=200, grid_points=40, show=False)
    finally:
        ds._MAX_SUBSETS = old_max
v_, l_ = by[old_max], by[1]
check("the results do not depend on the solver: the same call with every eta solved as a linear program (the cap "
      "forced to 1) gives the same robust CIs (1e-9) as with the vertices",
      np.allclose(v_["table"][["lb", "ub"]].to_numpy(), l_["table"][["lb", "ub"]].to_numpy(), rtol=0, atol=1e-9)
      and v_["used"]["eta_solver"] == "vertices" and l_["used"]["eta_solver"] == "lp",
      (v_["table"][["lb", "ub"]].to_numpy(), l_["table"][["lb", "ub"]].to_numpy()))
notice = [w for w in l_["warnings"] if "linear program" in w["message"]]
check("  ... and only the linear-program run carries the notice, with level 'notice' and an action that says the "
      "results do not depend on the solver", len(notice) == 1 and notice[0]["level"] == "notice"
      and "do not depend on the solver" in notice[0]["action"]
      and not any("linear program" in w["message"] for w in v_["warnings"]), l_["warnings"])

# ---- review r1-B, S2-7: "eta_solver" says what ran, not what the count of subsets predicts ------------------------
b3 = np.r_[rng2.normal(scale=0.05, size=3), 0.5, 0.6]
real = ds._dual_vertices
ds._dual_vertices = lambda X, sd: None                   # an enumeration that finds no vertex (as with sd 1e8 apart)
try:
    f_ = ds.honest_did(b3, np.diag(np.full(5, 0.01)), 3, 2, M=[0.5], sims=200, grid_points=40, show=False)
finally:
    ds._dual_vertices = real
n_ = ds.honest_did(b3, np.diag(np.full(5, 0.01)), 3, 2, M=[0.5], sims=200, grid_points=40, show=False)
note = [w["message"] for w in f_["warnings"] if "linear program" in w["message"]]
check("an enumeration that returns no vertices with few subsets (3 pre, 2 post): used['eta_solver'] is 'lp', not "
      "the 'vertices' the count predicts, the notice says 2 post periods and that the enumeration found none, and "
      "the CI equals the one from the vertices (1e-9)",
      ds._eta_solver(3, 2, "relative_magnitude") == "vertices" and f_["used"]["eta_solver"] == "lp"
      and len(note) == 1 and "with 2 post periods" in note[0] and "found none" in note[0]
      and "too many to enumerate" not in note[0]
      and np.allclose(f_["table"][["lb", "ub"]].to_numpy(), n_["table"][["lb", "ub"]].to_numpy(), rtol=0, atol=1e-9),
      (f_["used"]["eta_solver"], note))
check("  ... and the next call, with the enumeration back, says 'vertices' again (the record is per call)",
      n_["used"]["eta_solver"] == "vertices" and not any("linear program" in w["message"] for w in n_["warnings"]))
notice_many = [w["message"] for w in l_["warnings"] if "linear program" in w["message"]]
check("the notice of the forced-cap run gives the number of post periods (2) and the reason 'too many to enumerate'",
      "with 2 post periods" in notice_many[0] and "too many to enumerate" in notice_many[0], notice_many)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
