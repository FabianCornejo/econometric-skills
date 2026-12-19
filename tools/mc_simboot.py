"""Monte Carlo of a bootstrap from the simulator for estimation.emm and indirect_inference (v2.12.20, passo 0).
THROWAWAY BRANCH mc-simboot-run: a prototype that measures which interval to use before the function is written.

For each sample: the original fit (as a user would run it), then B refits on data simulated at the estimate with
fresh data shocks and fresh simulation shocks, starting from the estimate only, the rank test skipped (it is
85% to 90% of the time and the refits do not need it). Each refit records estimates, standard errors and
convergence; the intervals (percentile, basic, bias-corrected normal, studentized) are computed afterwards.

Cells:
  sv1000, sv2000  stochastic volatility through a GARCH(1,1)-t score, hac_lags="andrews" (tools/mc_emm.py; the
                  same data seeds as there, so the original fits repeat the v2.12.18 records)
  aremm500        AR(1) (0.5, 1) through a Gaussian AR(2) score, outer product, N = 20 n
  ii500           AR(1) 0.5 through autocorrelations 1 to 4, H = 10 sets, cov_shocks of 200 sets

    python tools/mc_simboot.py --cell sv1000 --first 0 --reps 20 --B 399 --procs 4 --out res.jsonl
"""
import argparse
import json
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
import estimation as est  # noqa: E402
import mc_emm as sv  # noqa: E402

_REAL_RANK = est._gmm_rank_test


def _no_rank(*a, **k):
    return (1e9,)


def g6(v):
    return [float(f"{x:.6g}") if np.isfinite(x) else None for x in np.asarray(v, float)]


# --- AR(1) designs -----------------------------------------------------------------------------------------------
BURN = 50


def ar_sim(r, e):
    phi = r[0]
    s = r[1] if len(r) > 1 else 1.0
    x0 = e[0] / np.sqrt(1 - min(phi ** 2, 0.99))
    x, _ = signal.lfilter([1.0], [1.0, -phi], e[1:], zi=[phi * x0])
    return s * np.concatenate([[x0], x])[BURN:]


def ar2_loglik(th, y):
    c, p1, p2, ls = th
    u = y[2:] - c - p1 * y[1:-1] - p2 * y[:-2]
    return -0.5 * np.log(2 * np.pi) - ls - 0.5 * u * u * np.exp(-2 * ls)


def acf4(y):
    y = y - y.mean()
    d = y @ y
    return np.array([y[j:] @ y[:-j] / d for j in range(1, 5)])


# --- cells: (truth, names, draw data shocks, draw simulation arguments, fit) -------------------------------------
def cell_spec(cell):
    if cell.startswith("sv"):
        n = int(cell[2:])

        def data(g):
            return (g.standard_normal(n), g.standard_normal(n))

        def simargs(g):
            return {"shocks": (g.standard_normal(25 * n), g.standard_normal(25 * n))}

        def fit(y, rho0, extra, **kw):
            return est.emm(sv.simulate, kw.pop("shocks"), y, sv.garch_t_loglik, rho0=rho0, theta0=extra,
                           names=sv.NAMES, bounds=sv.BOUNDS, hac_lags="andrews", show=False, **kw)
        return dict(n=n, truth=sv.TRUE, sim=sv.simulate, data=data, simargs=simargs, fit=fit,
                    rho0=lambda y: [0.95, 0.2, float(np.std(y)) * 0.8], extra0=sv.TH0, emm=True)
    if cell == "aremm500":
        n = 500

        def data(g):
            return g.standard_normal(n + BURN)

        def simargs(g):
            return {"shocks": g.standard_normal(20 * n + BURN)}

        def fit(y, rho0, extra, **kw):
            return est.emm(ar_sim, kw.pop("shocks"), y, ar2_loglik, rho0=rho0, theta0=extra, names=["phi", "sigma"],
                           bounds=[(-0.95, 0.95), (1e-3, None)], show=False, **kw)
        return dict(n=n, truth=np.array([0.5, 1.0]), sim=ar_sim, data=data, simargs=simargs, fit=fit,
                    rho0=lambda y: [0.3, float(np.std(y))], extra0=[0.0, 0.3, 0.0, 0.0], emm=True)
    if cell == "ii500":
        n = 500

        def data(g):
            return g.standard_normal(n + BURN)

        def simargs(g):
            return {"shocks": [g.standard_normal(n + BURN) for _ in range(10)],
                    "cov_shocks": [g.standard_normal(n + BURN) for _ in range(200)]}

        def fit(y, rho0, extra, **kw):
            return est.indirect_inference(ar_sim, kw.pop("shocks"), y, acf4, rho0, names=["phi"],
                                          bounds=[(-0.95, 0.95)], show=False, **kw)
        return dict(n=n, truth=np.array([0.5]), sim=ar_sim, data=data, simargs=simargs, fit=fit,
                    rho0=lambda y: [0.3], extra0=None, emm=False)
    raise ValueError(cell)


def one(args):
    cell, i, B = args
    sp = cell_spec(cell)
    rec = {"cell": cell, "rep": i, "B": B}
    t0 = time.time()
    if cell.startswith("sv"):                               # the seeds of tools/mc_emm.py
        g = np.random.default_rng([2121, sp["n"], i])
        y = sp["sim"](sp["truth"], sp["data"](g))
        sa = {"shocks": (g.standard_normal(25 * sp["n"]), g.standard_normal(25 * sp["n"]))}
    else:
        g = np.random.default_rng(zlib.crc32(f"{cell}|{i}".encode()))
        y = sp["sim"](sp["truth"], sp["data"](g))
        sa = sp["simargs"](g)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = sp["fit"](y, sp["rho0"](y), sp["extra0"], **sa)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        return rec
    t = f["table"]
    rh = f["params"].to_numpy()
    rec.update(est=g6(rh), se=g6(t["se"]), lo=g6(t["ci_low"]), hi=g6(t["ci_high"]), converged=bool(f["converged"]),
               levels=[w["level"] for w in f["warnings"]], msgs=[w["message"][:80] for w in f["warnings"]],
               fit_seconds=round(time.time() - t0, 1))
    extra = f["theta"].to_numpy() if sp["emm"] else None
    bs, bse, bconv, berr = [], [], [], []
    t1 = time.time()
    est._gmm_rank_test = _no_rank
    try:
        for b in range(B):
            gb = np.random.default_rng(zlib.crc32(f"boot|{cell}|{i}|{b}".encode()))
            try:
                yb = sp["sim"](rh, sp["data"](gb))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fb = sp["fit"](yb, rh, extra, starts=[], **sp["simargs"](gb))
                bs.append(g6(fb["params"]))
                bse.append(g6(fb["table"]["se"]))
                bconv.append(bool(fb["converged"]))
            except Exception as e:
                berr.append(f"{type(e).__name__}: {e}"[:120])
    finally:
        est._gmm_rank_test = _REAL_RANK
    rec.update(boot_est=bs, boot_se=bse, boot_conv=bconv, boot_errors=berr,
               boot_seconds=round(time.time() - t1, 1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--B", type=int, default=399)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.cell, i, a.B) for i in range(a.first, a.first + a.reps)]
    with open(a.out, "w") as fh:
        if a.procs > 1:
            with Pool(a.procs) as p:
                for rec in p.imap_unordered(one, jobs):
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    print(json.dumps({k: rec.get(k) for k in ("cell", "rep", "est", "fit_seconds", "boot_seconds",
                                                               "error")}), flush=True)
        else:
            for j in jobs:
                rec = one(j)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(json.dumps({k: rec.get(k) for k in ("cell", "rep", "est", "fit_seconds", "boot_seconds",
                                                           "error")}), flush=True)


if __name__ == "__main__":
    main()
