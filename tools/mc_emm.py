"""Monte Carlo of estimation.emm in stochastic volatility (v2.12.1): coverage of the 95% intervals and size of J.

Model: r_t = s_y exp(w_t) z_t, w_t = a w_{t-1} + s_w eta_t, (a, s_w, s_y) = (0.90, 0.30, 1.00), no leverage.
Auxiliary: GARCH(1,1) with Student t errors (the v2.12.0 validation's), N = 25 n simulated rows, starts and
bounds as there. Weight: the outer product (hac_lags=None) or Andrews' bandwidth (hac_lags="andrews").
Each replicate draws new data and new simulation shocks from seeds fixed by (n, replicate), so the two weights
see the same samples. One JSON line per replicate.

    python tools/mc_emm.py --n 1000 --weight andrews --first 0 --reps 10 --procs 4 --out res.jsonl
"""
import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
import estimation as est  # noqa: E402

TRUE = np.array([0.90, 0.30, 1.00])
NAMES = ["a", "s_w", "s_y"]
BOUNDS = [(0.0, 0.999), (1e-4, 3.0), (1e-3, None)]
TH0 = [0.0, np.log(0.05), -2.5, 2.5, np.log(3.0)]


def simulate(rho, shocks):
    a, s_w, s_y = rho
    z, eta = shocks
    w0 = s_w * eta[0] / np.sqrt(1 - a * a)
    w, _ = signal.lfilter([s_w], [1.0, -a], eta[1:], zi=[a * w0])
    return np.exp(np.concatenate([[w0], w])) * s_y * z


def garch_t_loglik(theta, y):
    mu, omega = theta[0], np.exp(theta[1])
    alpha, beta = 1 / (1 + np.exp(-theta[2])), 1 / (1 + np.exp(-theta[3]))
    nu = 2 + np.exp(theta[4])
    u = y - mu
    s0 = omega / max(1e-8, 1 - alpha - beta)
    s2, _ = signal.lfilter([1.0], [1.0, -beta], omega + alpha * u[:-1] ** 2, zi=[beta * s0])
    s2 = np.concatenate([[s0], s2])
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2) * s2)
            - (nu + 1) / 2 * np.log1p(u * u / ((nu - 2) * s2)))


def one(args):
    n, weight, i = args
    g = np.random.default_rng([2121, n, i])
    y = simulate(TRUE, (g.standard_normal(n), g.standard_normal(n)))
    shocks = (g.standard_normal(25 * n), g.standard_normal(25 * n))
    t0 = time.time()
    rec = {"n": n, "weight": weight, "rep": i}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = est.emm(simulate, shocks, y, garch_t_loglik, rho0=[0.95, 0.2, float(np.std(y)) * 0.8], theta0=TH0,
                        names=NAMES, bounds=BOUNDS, hac_lags="andrews" if weight == "andrews" else None, show=False)
        t = f["table"]
        rec.update({
            "est": t["estimate"].tolist(), "se": t["se"].tolist(), "lo": t["ci_low"].tolist(),
            "hi": t["ci_high"].tolist(), "j": f["j"], "j_p": f["j_p"], "converged": f["converged"],
            "hac_lags": f["used"]["hac_lags"], "andrews_lags": f["used"]["andrews_lags"],
            "band_warning": any("serially correlated" in w["message"] for w in f["warnings"]),
            "warnings": [w["message"][:90] for w in f["warnings"]]})
    except Exception as e:                                   # a failed replicate is recorded, not hidden
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--weight", choices=["outer", "andrews"], required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.n, a.weight, i) for i in range(a.first, a.first + a.reps)]
    with open(a.out, "w", encoding="utf-8") as fh, Pool(a.procs) as pool:
        for rec in pool.imap_unordered(one, jobs):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(rec["rep"], rec.get("error", ""), rec["seconds"], flush=True)


if __name__ == "__main__":
    main()
