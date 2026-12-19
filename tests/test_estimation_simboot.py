"""
estimation.py: sim_bootstrap (v2.12.20), the bootstrap from the simulator for emm and indirect_inference, and the
notice of emm on its asymptotic intervals (EMM-01).

References, none of them the implementation:
  - closed form: in the location-scale model y = mu + sigma e matched by the mean and the standard deviation
    (indirect_inference, exactly identified, H simulated sets), the estimate is
    sigma = sd(y) / mean_h sd(e_h), mu = mean(y) - sigma mean_h mean(e_h); every refit is recomputed here from the
    shocks the draw functions return, through the documented seeding (np.random.SeedSequence(seed).spawn(B), one
    Generator per refit, draw_data before draw_sim);
  - the four intervals written here from order statistics (linear interpolation between the sorted refits), not
    with np.quantile;
  - known truth: coverage of the studentized interval in that model, with the band fixed before from 600 other
    samples (claude/scripts/v21220/t_faixa_cobertura.py of the development repository: 0.922 and 0.920).

Run from the repository root:  python3 tests/test_estimation_simboot.py
Needs: numpy, pandas, scipy. Everything runs under main(), so that the check with procs=2 also works where processes
start by importing this file (Windows).
"""
import contextlib
import functools
import io
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import numpy as np
from scipy import signal

import _console  # noqa: E402,F401  (Windows-safe console output)
import estimation as est
from reporting import _finding as _f_

ok = []
H, N_LS = 5, 120


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {info}"))


def ls_sim(r, e):                         # location-scale: y = mu + sigma e
    return r[0] + r[1] * e


def ls_stat(y):
    return np.array([y.mean(), y.std()])


def ls_data(g):
    return g.standard_normal(N_LS)


def ls_shocks(g):
    return [g.standard_normal(N_LS) for _ in range(H)]


def ls_closed(y, sh):
    s1 = y.std() / np.mean([e.std() for e in sh])
    return np.array([y.mean() - s1 * np.mean([e.mean() for e in sh]), s1])


def ls_data_dies(g):                       # a process that stops: the pool breaks (review r2 of v2.12.20, S3-3)
    os._exit(3)


def ls_data_short(g):                     # one row short: the size check
    return g.standard_normal(N_LS - 1)


class Flaky:
    """A simulator that raises for data sets whose first shock is above a cut (refits lost on purpose)."""
    def __init__(self, cut):
        self.cut = cut

    def __call__(self, r, e):
        if len(e) == N_LS and e[0] > self.cut:
            raise ValueError("flaky simulator")
        return r[0] + r[1] * e


def ar_sim(r, e):                          # AR(1) (phi, sigma), 50 rows of burn-in
    x0 = e[0] / np.sqrt(1 - min(r[0] ** 2, 0.99))
    x, _ = signal.lfilter([1.0], [1.0, -r[0]], e[1:], zi=[r[0] * x0])
    return r[1] * np.concatenate([[x0], x])[50:]


def ar_sim_ignores_sigma(r, e):            # sigma does not enter: a zero column of the Jacobian
    return ar_sim([r[0], 1.0], e)


def ar2_ll(th, y):
    c, p1, p2, ls = th
    u = y[2:] - c - p1 * y[1:-1] - p2 * y[:-2]
    return -0.5 * np.log(2 * np.pi) - ls - 0.5 * u * u * np.exp(-2 * ls)


def order_q(x, p):                         # linear interpolation between order statistics, written here
    s = np.sort(x)
    h = (len(s) - 1) * p
    lo = int(np.floor(h))
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def safe(f):
    """The result of f(), or None when it raises: a check that reads it then fails instead of stopping the file."""
    try:
        return f()
    except Exception as e:                                   # noqa: BLE001
        print(f"  (raised {type(e).__name__}: {str(e)[:120]})")
        return None


def first_max(seed, B, n_cs=0):
    """For each refit of the documented seeding, the largest first shock among the data set and the H simulated sets
    (a Flaky simulator with cut c fails a refit exactly when that maximum is above c)."""
    out = []
    for ss in np.random.SeedSequence(seed).spawn(B):
        gb = np.random.default_rng(ss)
        d0 = ls_data(gb)[0]
        out.append(max([d0] + [e_[0] for e_ in ls_shocks(gb)]))
    return np.array(out)


def ls_args(y, sh, cov=None, bounds=((None, None), (1e-6, None))):
    a = dict(simulate=ls_sim, shocks=sh, y=y, statistic=ls_stat, rho0=[1.0, 1.0], names=["mu", "sigma"],
             bounds=list(bounds))
    if cov is not None:
        a["cov"] = cov
    return a


def main():
    warnings.simplefilter("ignore")
    g = np.random.default_rng(7)
    y = 2 + 3 * g.standard_normal(N_LS)
    sh = ls_shocks(g)
    s2 = y.var()
    cov = np.diag([s2 / N_LS, s2 / (2 * N_LS)])
    B = 60

    # --- 1. replication by the closed form ---------------------------------------------------------------------------
    r = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=B, seed=11, show=False)
    rho = ls_closed(y, sh)
    ref = []
    for ss in np.random.SeedSequence(11).spawn(B):
        gb = np.random.default_rng(ss)
        yb = ls_sim(rho, ls_data(gb))
        ref.append(ls_closed(yb, ls_shocks(gb)))
    ref = np.array(ref)
    check("sim_bootstrap: the original estimate equals the closed form (1e-10 relative)",
          np.max(np.abs(r["table"]["estimate"].to_numpy() - rho) / np.abs(rho)) < 1e-10, (r["table"], rho))
    check("sim_bootstrap: every refit equals the closed form on the same draws (1e-10 relative), in order",
          r["draws"].shape == (B, 2) and np.max(np.abs(r["draws"] - ref) / np.abs(ref)) < 1e-10,
          np.max(np.abs(r["draws"] - ref)) if r["draws"].shape == ref.shape else r["draws"].shape)
    check("sim_bootstrap: se is the SD of the refits and bias their mean minus the estimate",
          np.allclose(r["table"]["se"], ref.std(0, ddof=1), rtol=1e-9)
          and np.allclose(r["table"]["bias"], ref.mean(0) - rho, rtol=1e-8, atol=1e-12), r["table"])

    # --- 2. the four intervals, from order statistics written here -----------------------------------------------------
    E = r["draws"]
    se0 = r["fit"]["table"]["se"].to_numpy()
    iv = r["intervals"]
    pct = [(order_q(E[:, j], 0.025), order_q(E[:, j], 0.975)) for j in range(2)]
    check("sim_bootstrap: percentile interval = order statistics 2.5% and 97.5% of the refits",
          np.allclose(iv[("percentile", "low")], [p[0] for p in pct], rtol=1e-12)
          and np.allclose(iv[("percentile", "high")], [p[1] for p in pct], rtol=1e-12), iv)
    check("sim_bootstrap: basic interval = 2 estimate - the percentile limits, crossed",
          np.allclose(iv[("basic", "low")], 2 * rho - np.array([p[1] for p in pct]), rtol=1e-12)
          and np.allclose(iv[("basic", "high")], 2 * rho - np.array([p[0] for p in pct]), rtol=1e-12), iv)
    sd, bias = E.std(0, ddof=1), E.mean(0) - rho
    check("sim_bootstrap: bias-corrected normal = estimate - bias -/+ 1.959964 SD of the refits",
          np.allclose(iv[("bias-corrected normal", "low")], rho - bias - 1.959963984540054 * sd, rtol=1e-10)
          and np.allclose(iv[("bias-corrected normal", "high")], rho - bias + 1.959963984540054 * sd, rtol=1e-10), iv)
    # studentized, by the closed form of the standard errors: exactly identified, so the sandwich is
    # (1 + 1/H) Bm^-1 V Bm^-T with Bm = [[1, mean of the e], [0, mean SD of the e]] (the Jacobian of the simulated
    # statistics), V the cov passed (kept in every refit)
    def se_closed(shs):
        Bm = np.array([[1.0, np.mean([e_.mean() for e_ in shs])], [0.0, np.mean([e_.std() for e_ in shs])]])
        Bi = np.linalg.inv(Bm)
        return np.sqrt(np.diag((1 + 1 / H) * Bi @ cov @ Bi.T))

    se_ref0 = se_closed(sh)
    S = []
    for ss in np.random.SeedSequence(11).spawn(B):
        gb = np.random.default_rng(ss)
        ls_data(gb)                                              # the data draw comes first
        S.append(se_closed(ls_shocks(gb)))
    S = np.array(S)
    st_lo = [rho[j] - order_q((E[:, j] - rho[j]) / S[:, j], 0.975) * se_ref0[j] for j in range(2)]
    st_hi = [rho[j] - order_q((E[:, j] - rho[j]) / S[:, j], 0.025) * se_ref0[j] for j in range(2)]
    check("sim_bootstrap: the original standard errors equal the closed-form sandwich (1e-8 relative)",
          np.allclose(se0, se_ref0, rtol=1e-8), (se0, se_ref0))
    check("sim_bootstrap: studentized interval = estimate - quantiles of (refit - estimate) / refit SE times the SE, "
          "with the refit SE from the closed form",
          np.allclose(iv[("studentized", "low")], st_lo, rtol=1e-7)
          and np.allclose(iv[("studentized", "high")], st_hi, rtol=1e-7), (iv, st_lo, st_hi))
    check("sim_bootstrap: the table's interval is the studentized one by default, and the asymptotic one is kept",
          r["used"]["interval"] == "studentized"
          and np.allclose(r["table"]["ci_low"], iv[("studentized", "low")], equal_nan=True)
          and np.allclose(r["table"]["asym_ci_low"], r["fit"]["table"]["ci_low"], equal_nan=True), r["table"])
    check("sim_bootstrap: the studentized interval is finite here (standard errors in the fit and the refits)",
          bool(np.all(np.isfinite(iv[("studentized", "low")]))) and bool(np.all(np.isfinite(se0))), iv)

    # --- 3. known truth: coverage (band fixed before, 3 standard errors around 0.92) ---------------------------------
    R = 150
    hit = []
    for i in range(R):
        gi = np.random.default_rng(i)
        yi = 2 + 3 * gi.standard_normal(100)
        v = yi.var()
        a = dict(simulate=ls_sim, shocks=[gi.standard_normal(100) for _ in range(H)], y=yi, statistic=ls_stat,
                 rho0=[1.0, 1.0], cov=np.diag([v / 100, v / 200]), bounds=[(None, None), (1e-6, None)])
        ri = est.sim_bootstrap(est.indirect_inference, a, lambda gg: gg.standard_normal(100),
                               lambda gg: [gg.standard_normal(100) for _ in range(H)], B=50, seed=i, show=False)
        t = ri["table"]
        hit.append((t["ci_low"].to_numpy() <= [2, 3]) & ([2, 3] <= t["ci_high"].to_numpy()))
    c = np.mean(hit, 0)
    check(f"sim_bootstrap: studentized coverage of mu and sigma within 0.92 -/+ 0.066 over {R} samples (n 100, B 50)",
          bool(np.all((c > 0.854) & (c < 0.986))), c)

    # --- 4. seeds, processes, refusals ---------------------------------------------------------------------------------
    r1 = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=50, seed=3, show=False)
    r2 = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=50, seed=3, procs=2,
                           show=False)
    r3 = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=50, seed=4, show=False)
    check("sim_bootstrap: the same seed gives the same refits with procs=1 and procs=2; another seed, other refits",
          np.array_equal(r1["draws"], r2["draws"]) and not np.array_equal(r1["draws"], r3["draws"]))

    def raises(f, *frag):
        try:
            f()
        except ValueError as e:
            return all(x in str(e) for x in frag)
        return False

    check("sim_bootstrap: refuses an estimator other than emm and indirect_inference",
          raises(lambda: est.sim_bootstrap(est.gmm, {}, ls_data, ls_shocks), "estimation.emm or"))
    check("sim_bootstrap: refuses args that are not a dict, or with an argument the estimator does not take",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, [1], ls_data, ls_shocks), "must be a dict")
          and raises(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, sh), "aux_loglik": 1}, ls_data,
                                               ls_shocks), "does not match"))
    check("sim_bootstrap: refuses B under 50, an unknown interval, procs 0",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data, ls_shocks, B=49), "at least 50")
          and raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data, ls_shocks,
                                               interval="bca"), "interval must be")
          and raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data, ls_shocks, procs=0),
                     "procs"))
    check("sim_bootstrap: refuses draw_data that gives a data set of another size, and says the sizes",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data_short, ls_shocks, B=50),
                 f"{N_LS - 1} rows for {N_LS}"))
    check("sim_bootstrap: with procs=2, a lambda in args is refused with a message of the skill",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, sh), "statistic": lambda z: ls_stat(z)},
                                           ls_data, ls_shocks, B=50, procs=2), "procs > 1 needs functions"))

    try:                                     # any other exception is a FAIL here, not a crash of the file
        est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data_dies, ls_shocks, B=50, procs=2)
        broke = ("none", False)
    except Exception as e:
        broke = (type(e).__name__, "the processes stopped" in str(e))
    check("sim_bootstrap: with procs=2, a process that stops is turned into a message of the skill (BrokenProcessPool)",
          broke == ("ValueError", True), broke)

    # --- 5. lost refits ---------------------------------------------------------------------------------------------
    # the original simulation shocks start at -2, under every cut below, so that only refits can fail
    shf = [np.r_[-2.0, e_[1:]] for e_ in sh]
    rl = est.sim_bootstrap(est.indirect_inference, {**ls_args(y, shf, cov), "simulate": Flaky(1.0)}, ls_data,
                           ls_shocks, B=100, seed=5, show=False)
    lost = rl["B"] - rl["B_kept"]
    wl = [w for w in rl["warnings"] if w["level"] == "warning" and "refits were lost" in w["message"]]
    check("sim_bootstrap: refits that raise are counted as errors and left out, with a warning above 5%",
          lost == rl["failures"]["error"] and lost > 5 and len(rl["draws"]) == rl["B_kept"] and len(wl) == 1
          and f"{lost} of 100 refits" in wl[0]["message"] and "flaky simulator" in wl[0]["message"],
          (lost, rl["failures"], rl["warnings"]))
    rk = est.sim_bootstrap(est.indirect_inference, {**ls_args(y, shf, cov), "simulate": Flaky(3.0)}, ls_data,
                           ls_shocks, B=100, seed=5, show=False)
    lk = rk["B"] - rk["B_kept"]
    check("sim_bootstrap: up to 5% lost is a notice, not a warning (one case of each side of the cut)",
          1 <= lk <= 5 and any(w["level"] == "notice" and "refits were lost" in w["message"] for w in rk["warnings"])
          and not any(w["level"] == "warning" and "refits were lost" in w["message"] for w in rk["warnings"]),
          (lk, rk["warnings"]))
    fm = np.sort(first_max(5, 100))
    for k_lost, level in ((5, "notice"), (6, "warning"), (9, "warning")):
        cut = (fm[-k_lost - 1] + fm[-k_lost]) / 2            # exactly k_lost refits above the cut
        rx = safe(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, shf, cov), "simulate": Flaky(cut)},
                                            ls_data, ls_shocks, B=100, seed=5, show=False))
        got = [w["level"] for w in (rx or {}).get("warnings", []) if "refits were lost" in w["message"]]
        check(f"sim_bootstrap: {k_lost} of 100 refits lost gives a {level} (the cut is more than 5%)",
              rx is not None and rx["B"] - rx["B_kept"] == k_lost and got == [level], (rx and rx["failures"], got))
    fm60 = np.sort(first_max(5, 60))
    for kept, ok_ in ((19, False), (20, True)):
        cut = (fm60[kept - 1] + fm60[kept]) / 2               # exactly `kept` refits under the cut
        rx = safe(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, shf, cov), "simulate": Flaky(cut)},
                                            ls_data, ls_shocks, B=60, seed=5, show=False))
        check(f"sim_bootstrap: {kept} refits kept " + ("is enough" if ok_ else "is an error of the skill"),
              (rx is not None and rx["B_kept"] == kept) if ok_ else raises(
                  lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, shf, cov), "simulate": Flaky(cut)},
                                            ls_data, ls_shocks, B=60, seed=5, show=False), "only 19 of 60 refits"),
              rx and rx["B_kept"])
    check("sim_bootstrap: fewer than 20 refits kept is an error of the skill",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, shf, cov), "simulate": Flaky(-1.5)},
                                           ls_data, ls_shocks, B=60, seed=5, show=False), "refits gave an estimate"))

    # refits that do not converge or give NaN: the estimator is wrapped (procs=1 only) so that some refits come back
    # with converged False and others with a NaN estimate; each is counted under its own cause
    real_ii = est.indirect_inference
    calls = {"n": 0}

    @functools.wraps(real_ii)                     # the same signature, which sim_bootstrap reads
    def wrapped(*a_, **k_):
        f_ = real_ii(*a_, **k_)
        calls["n"] += 1
        if calls["n"] > 1 and calls["n"] % 7 == 0:
            f_ = {**f_, "converged": False}
        elif calls["n"] > 1 and calls["n"] % 11 == 0:
            f_ = {**f_, "params": f_["params"] * np.nan}
        return f_
    est.indirect_inference = wrapped
    try:
        rw = est.sim_bootstrap(wrapped, ls_args(y, sh, cov), ls_data, ls_shocks, B=77, seed=9, show=False)
    finally:
        est.indirect_inference = real_ii
    exp_nc = sum(1 for c_ in range(2, 79) if c_ % 7 == 0)
    exp_nf = sum(1 for c_ in range(2, 79) if c_ % 7 != 0 and c_ % 11 == 0)
    check("sim_bootstrap: refits that do not converge and refits with NaN are left out, each counted under its cause",
          rw["failures"] == {"error": 0, "not converged": exp_nc, "not finite": exp_nf}
          and rw["B_kept"] == 77 - exp_nc - exp_nf and bool(np.all(np.isfinite(rw["draws"]))),
          (rw["failures"], exp_nc, exp_nf))
    # cov_shocks: drawn again in every refit, by draw_data (one data set, then one per set of cov_shocks)
    cnt = {"n": 0}

    def ls_data_counted(gg):
        cnt["n"] += 1
        return gg.standard_normal(N_LS)
    gcs = np.random.default_rng(12)
    a_cs = {**ls_args(y, sh), "cov_shocks": [gcs.standard_normal(N_LS) for _ in range(30)]}
    rc = safe(lambda: est.sim_bootstrap(est.indirect_inference, a_cs, ls_data_counted, ls_shocks, B=50, seed=13,
                                        show=False))
    check("sim_bootstrap with cov_shocks: draw_data is called 1 + 30 times per refit and 'used' says the covariance is "
          "drawn again; the studentized interval is finite",
          rc is not None and cnt["n"] == 50 * 31 and rc["used"]["cov_in_refits"] == "cov_shocks drawn again"
          and bool(np.all(np.isfinite(rc["table"]["ci_low"]))), (cnt["n"], rc and rc["used"]["cov_in_refits"]))

    # --- 6. findings: bound, the original fit, no standard errors, show --------------------------------------------------
    rb = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=((None, None), (2.9, None))), ls_data,
                           ls_shocks, B=60, seed=6, show=False)
    share = np.mean(rb["draws"][:, 1] <= 2.9 + 1e-7)
    wb = [w for w in rb["warnings"] if "end on a bound" in w["message"]]
    check("sim_bootstrap: a warning names the parameter whose refits pile on a bound (more than 5%), not the other",
          share > 0.05 and len(wb) == 1 and "['sigma']" in wb[0]["message"] and "mu" not in wb[0]["message"],
          (share, rb["warnings"]))
    sig = float(r["table"]["estimate"]["sigma"])
    ru = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=((None, None), (1e-6, sig * 1.01))),
                           ls_data, ls_shocks, B=60, seed=6, show=False)
    wu = [w for w in ru["warnings"] if "end on a bound" in w["message"]]
    check("sim_bootstrap: the same warning for refits piled on an upper bound",
          np.mean(ru["draws"][:, 1] >= sig * 1.01 - 1e-7) > 0.05 and len(wu) == 1 and "['sigma']" in wu[0]["message"],
          ru["warnings"])
    q80 = float(np.quantile(r["draws"][:, 1], 0.8))          # the same seed as r: about 20% of the refits reach it
    rq = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=((None, None), (1e-6, q80))),
                                        ls_data, ls_shocks, B=B, seed=11, show=False))
    shq = np.mean(rq["draws"][:, 1] >= q80 - 1e-7) if rq else np.nan
    check("sim_bootstrap: about 20% of the refits on the bound (between 5% and 50%) gives the warning",
          rq is not None and 0.1 < shq < 0.4 and any("end on a bound" in w["message"] for w in rq["warnings"]), shq)
    q20 = float(np.quantile(r["draws"][:, 1], 0.2))          # and the lower bound
    rq2 = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=((None, None), (q20, None))),
                                         ls_data, ls_shocks, B=B, seed=11, show=False))
    shq2 = np.mean(rq2["draws"][:, 1] <= q20 + 1e-7) if rq2 else np.nan
    check("sim_bootstrap: about 20% of the refits on a lower bound gives the warning too",
          rq2 is not None and 0.1 < shq2 < 0.4 and any("end on a bound" in w["message"] for w in rq2["warnings"]), shq2)
    check("sim_bootstrap: no bound warning when the refits stay inside (the same data, bound far away)",
          not any("end on a bound" in w["message"] for w in r["warnings"]), r["warnings"])
    rn = est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data, ls_shocks, B=50, seed=8, show=False)
    check("sim_bootstrap: without a covariance the studentized interval is NaN with a warning, the others are there",
          bool(np.all(np.isnan(rn["table"]["ci_low"]))) and bool(np.all(np.isfinite(rn["intervals"][("basic", "low")])))
          and any(w["level"] == "warning" and "studentized interval needs" in w["message"] for w in rn["warnings"])
          and [(w["level"], w["message"][:60]) for w in rn["warnings"] if "the original fit has" in w["message"]]
          == [("warning", "the original fit has a warning: no covariance of the data st")]
          and not any("exactly identified" in w["message"] for w in rn["warnings"]),
          rn["warnings"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        est.sim_bootstrap(est.indirect_inference, ls_args(y, sh), ls_data, ls_shocks, B=50, seed=8)
    out = buf.getvalue()
    check("sim_bootstrap: show prints the method, the kept refits, the table and each finding with its action",
          "Bootstrap from the simulator (indirect_inference, 50 refits, studentized interval)" in out
          and "50 of 50 refits kept; seed 8" in out and "asym_ci_low" in out and "WARNING" in out
          and "action: use another interval" in out, out)
    check("sim_bootstrap: 'used' and the keys of the result are exactly the documented ones",
          set(r["used"]) == {"estimator", "B", "B_kept", "seed", "alpha", "interval", "procs", "refit_starts",
                             "studentized_refits", "rank_test_in_refits", "cov_in_refits", "skill_version"}
          and r["used"]["studentized_refits"] == {"mu": B, "sigma": B}
          and set(r) == {"estimand", "method", "table", "intervals", "draws", "fit", "B", "B_kept", "failures", "used",
                         "warnings"}
          and r["used"]["cov_in_refits"] == "original" and rn["used"]["cov_in_refits"] is None
          and all(set(w) == {"level", "message", "action"} for w in r["warnings"] + rn["warnings"] + rl["warnings"]),
          (r["used"], list(r)))

    # --- 6b. review r1 of v2.12.20 ------------------------------------------------------------------------------------
    # one alpha per analysis (S2-1)
    r10 = safe(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, sh, cov), "alpha": 0.10}, ls_data,
                                         ls_shocks, B=B, seed=11, show=False))
    t10 = [rho[j] - order_q((E[:, j] - rho[j]) / S[:, j], 0.95) * se_ref0[j] for j in range(2)]
    check("sim_bootstrap: alpha in args (0.10) sets both intervals: the asymptotic one is 90% and the studentized "
          "one uses the 5% and 95% quantiles",
          r10 is not None and r10["used"]["alpha"] == 0.10
          and np.allclose(r10["table"]["asym_ci_low"], rho - 1.6448536269514722 * se0, rtol=1e-9)
          and np.allclose(r10["table"]["ci_low"], t10, rtol=1e-7), r10 and r10["table"])
    r10b = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=B, seed=11,
                                          alpha=0.10, show=False))
    check("sim_bootstrap: alpha passed to the function (none in args) also sets the asymptotic interval of the fit",
          r10b is not None and np.allclose(r10b["table"]["asym_ci_low"], rho - 1.6448536269514722 * se0, rtol=1e-9)
          and np.allclose(r10b["table"]["ci_low"], t10, rtol=1e-7), r10b and r10b["table"])
    check("sim_bootstrap: two different alphas are refused, and an alpha outside (0, 1)",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, sh, cov), "alpha": 0.10}, ls_data,
                                           ls_shocks, B=B, alpha=0.05), "one alpha per analysis")
          and raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=B,
                                               alpha=1.5), "between 0 and 1"))
    check("sim_bootstrap: a seed that is not an integer is refused",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=B,
                                           seed=None), "seed must be an integer")
          and raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=B,
                                               seed=True), "seed must be an integer"))
    # draw_sim of another size (S2-5)
    check("sim_bootstrap: draw_sim with another number of sets, or shorter sets, is refused",
          raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data,
                                           lambda gg: [gg.standard_normal(N_LS) for _ in range(H + 1)], B=B),
                 "another structure or size")
          and raises(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data,
                                               lambda gg: [gg.standard_normal(N_LS // 2) for _ in range(H)], B=B),
                     "another structure or size"))
    # an original fit that did not converge (S2-2)
    calls1 = {"n": 0}

    @functools.wraps(real_ii)
    def first_fails(*a_, **k_):
        f_ = real_ii(*a_, **k_)
        calls1["n"] += 1
        return {**f_, "converged": False} if calls1["n"] == 1 else f_
    est.indirect_inference = first_fails
    try:
        nc_ok = raises(lambda: est.sim_bootstrap(first_fails, ls_args(y, sh, cov), ls_data, ls_shocks, B=B),
                       "did not converge")
    finally:
        est.indirect_inference = real_ii
    check("sim_bootstrap: an original fit that did not converge is refused", nc_ok)
    # one parameter without a standard error in the original fit, the other with one (S2-2)
    calls2 = {"n": 0}

    @functools.wraps(real_ii)
    def sigma_no_se(*a_, **k_):
        f_ = real_ii(*a_, **k_)
        calls2["n"] += 1
        if calls2["n"] == 1:
            tb = f_["table"].copy()
            tb.loc["sigma", "se"] = np.nan
            f_ = {**f_, "table": tb}
        return f_
    est.indirect_inference = sigma_no_se
    try:
        rs1 = safe(lambda: est.sim_bootstrap(sigma_no_se, ls_args(y, sh, cov), ls_data, ls_shocks, B=B, seed=11,
                                             show=False))
    finally:
        est.indirect_inference = real_ii
    check("sim_bootstrap: only the parameter without a standard error in the original fit loses its intervals",
          rs1 is not None and bool(np.all(np.isnan(rs1["intervals"].loc["sigma"])))
          and bool(np.all(np.isfinite(rs1["intervals"].loc["mu"])))
          and any("no standard error for sigma (its warnings give the cause)" in w["message"] for w in rs1["warnings"]), rs1 and rs1["warnings"])
    # tails (S3-4): one case on each side of B alpha / 2 = 2.5
    tails = []
    for b_ in (99, 100):
        rt = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov), ls_data, ls_shocks, B=b_,
                                            seed=1, show=False))
        tails.append(rt is not None and any("fewer than 2.5 refits" in w["message"] for w in rt["warnings"]))
    check("sim_bootstrap: a notice when B alpha / 2 is under 2.5 (B = 99), none at 2.5 (B = 100)", tails == [True, False],
          tails)
    # an interval that passes a bound, with few refits on it (S2-4)
    lo_st, hi_st = r["intervals"][("studentized", "low")].to_numpy(), r["intervals"][("studentized", "high")].to_numpy()
    jb = [j for j in range(2) if lo_st[j] < np.quantile(r["draws"][:, j], 0.03)]
    if jb:
        bnd = float(np.quantile(r["draws"][:, jb[0]], 0.03))
        bb = [(None, None), (1e-6, None)]
        bb[jb[0]] = (bnd, None)
        rbx = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=bb), ls_data, ls_shocks,
                                             B=B, seed=11, show=False))
        nm_b = ["mu", "sigma"][jb[0]]
        wbx = [w for w in (rbx or {}).get("warnings", []) if "does not know the bound" in w["message"]]
    check("sim_bootstrap: a notice names the parameter whose studentized interval passes its bound (refits on it "
          "under 5%): report it cut at the bound, not the percentile interval, with the coverage of both (review r2, S2-1)",
          bool(jb) and rbx is not None and len(wbx) == 1 and f"interval of {nm_b} [" in wbx[0]["message"]
          and "report it cut at the bound, which does not change its coverage" in wbx[0]["action"]
          and "do not swap in the percentile interval" in wbx[0]["action"] and "s_y 44% to 57%" in wbx[0]["action"]
          and not any("end on a bound" in w["message"] for w in rbx["warnings"]), (jb, rbx and rbx["warnings"]))
    ju = [j for j in range(2) if hi_st[j] > np.quantile(r["draws"][:, j], 0.97)]
    if ju:
        bnu = float(np.quantile(r["draws"][:, ju[0]], 0.97))
        bu = [(None, None), (1e-6, None)]
        bu[ju[0]] = (bu[ju[0]][0], bnu)
        rbu = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=bu), ls_data, ls_shocks,
                                             B=B, seed=11, show=False))
        wbu = [w for w in (rbu or {}).get("warnings", []) if "does not know the bound" in w["message"]]
    if jb:
        rbp = safe(lambda: est.sim_bootstrap(est.indirect_inference, ls_args(y, sh, cov, bounds=bb), ls_data, ls_shocks,
                                             B=B, seed=11, interval="percentile", show=False))
    check("sim_bootstrap: the notice of an interval past a bound is judged on the interval chosen: with "
          "interval='percentile' (which stays inside) there is none where the studentized one passes the bound",
          bool(jb) and rbp is not None and rbp["table"]["ci_low"][nm_b] >= bnd - 1e-12
          and not any("does not know the bound" in w["message"] for w in rbp["warnings"]), (jb, rbp and rbp["warnings"]))
    check("sim_bootstrap: the same notice for an interval that passes an upper bound",
          bool(ju) and rbu is not None and len(wbu) == 1 and "upper bound" in wbu[0]["message"], (ju, rbu and rbu["warnings"]))
    lo_rq2 = rq2["table"]["ci_low"]["sigma"] if rq2 is not None else np.nan
    check("sim_bootstrap: a parameter whose refits pile on a bound (about 20% on the lower bound) gets that warning and "
          "not the notice of an interval that passes it (its interval does pass it here)",
          rq2 is not None and lo_rq2 < q20 and any("end on a bound" in w["message"] for w in rq2["warnings"])
          and not any("does not know the bound" in w["message"] for w in rq2["warnings"]), (lo_rq2, q20))
    bf = est._bound_findings(["p"], np.array([0.0]), np.array([0.1]), np.array([0.0]), np.array([np.inf]), _f_)
    check("emm and indirect_inference: the warning of an estimate at a bound says that a bootstrap from the simulator "
          "is not valid there either (it used to advise one)",
          len(bf) == 1 and "is not valid at a bound either (Andrews 2000)" in bf[0]["action"]
          and "and use a bootstrap" not in bf[0]["action"], bf)
    # refits without a standard error (S3-5): one case on each side of 20, and a standard error of 0
    def se_wrapped(kind_, k_bad):
        cnt_ = {"n": 0}

        @functools.wraps(real_ii)
        def w_(*a_, **k_):
            f_ = real_ii(*a_, **k_)
            cnt_["n"] += 1
            if 1 < cnt_["n"] <= 1 + k_bad:
                tb = f_["table"].copy()
                tb["se"] = np.nan if kind_ == "nan" else 0.0
                f_ = {**f_, "table": tb}
            return f_
        return w_
    outs = {}
    for kind_, k_bad in (("nan", 41), ("nan", 40), ("zero", 10), ("nan", 4), ("nan", 3)):
        w_ = se_wrapped(kind_, k_bad)
        est.indirect_inference = w_
        try:
            outs[(kind_, k_bad)] = safe(lambda: est.sim_bootstrap(w_, ls_args(y, sh, cov), ls_data, ls_shocks, B=60,
                                                                  seed=11, show=False))
        finally:
            est.indirect_inference = real_ii
    o41, o40, oz = outs[("nan", 41)], outs[("nan", 40)], outs[("zero", 10)]
    check("sim_bootstrap: 19 refits with a standard error leave the studentized interval NaN with a warning; 20 give it, "
          "with a notice that 40 of 60 were left out",
          o41 is not None and o40 is not None and bool(np.all(np.isnan(o41["table"]["ci_low"])))
          and any("needs the standard errors" in w["message"] for w in o41["warnings"])
          and bool(np.all(np.isfinite(o40["table"]["ci_low"]))) and o40["used"]["studentized_refits"]["mu"] == 20
          and any("left out of the studentized interval: mu (40 of 60)" in w["message"] for w in o40["warnings"]),
          (o41 and o41["warnings"], o40 and o40["warnings"]))
    o4, o3 = outs[("nan", 4)], outs[("nan", 3)]
    check("sim_bootstrap: 4 of 60 refits without a standard error (6.7%) give the notice, 3 of 60 (5%) do not",
          o4 is not None and o3 is not None
          and any("left out of the studentized interval" in w["message"] for w in o4["warnings"])
          and not any("left out of the studentized interval" in w["message"] for w in o3["warnings"]),
          (o4 and o4["warnings"], o3 and o3["warnings"]))
    check("sim_bootstrap: refits with a standard error of 0 are left out of the studentized interval and counted",
          oz is not None and oz["used"]["studentized_refits"] == {"mu": 50, "sigma": 50}, oz and oz["used"])
    # the order of the draws with cov_shocks
    seq = []

    def d_log(gg):
        seq.append("D")
        return gg.standard_normal(N_LS)

    def s_log(gg):
        seq.append("S")
        return [gg.standard_normal(N_LS) for _ in range(H)]
    safe(lambda: est.sim_bootstrap(est.indirect_inference, {**ls_args(y, sh), "cov_shocks": a_cs["cov_shocks"]}, d_log,
                                   s_log, B=50, seed=13, show=False))
    check("sim_bootstrap with cov_shocks: in each refit draw_data, then draw_sim, then draw_data for each set",
          seq[:32] == ["D", "S"] + ["D"] * 30 and seq[32:34] == ["D", "S"], seq[:34])

    # --- 7. emm: the refits and the notice --------------------------------------------------------------------------
    ga = np.random.default_rng(21)
    ya = ar_sim([0.5, 1.0], ga.standard_normal(350))
    ea = dict(simulate=ar_sim, shocks=ga.standard_normal(20 * 300 + 50), y=ya, aux_loglik=ar2_ll, rho0=[0.3, 1.0],
              theta0=[0.0, 0.3, 0.0, 0.0], names=["phi", "sigma"], bounds=[(-0.95, 0.95), (1e-3, None)])
    real_rank, ranks = est._gmm_rank_test, {"n": 0}

    def counted_rank(*a_, **k_):
        ranks["n"] += 1
        return real_rank(*a_, **k_)
    est._gmm_rank_test = counted_rank
    try:
        re = safe(lambda: est.sim_bootstrap(est.emm, ea, lambda gg: gg.standard_normal(350),
                                            lambda gg: gg.standard_normal(20 * 300 + 50), B=50, seed=2, show=False))
    finally:
        est._gmm_rank_test = real_rank
    re = re or {"B_kept": 0, "used": {}, "table": None, "fit": {"warnings": []}, "failures": None}
    check("sim_bootstrap with emm: refits kept, the rank test run once (the original fit) and not in the refits, "
          "studentized interval finite and around the estimate",
          ranks["n"] == 1 and re["table"] is not None and re["B_kept"] >= 48 and re["used"]["rank_test_in_refits"] is False and re["used"]["estimator"] == "emm"
          and bool(np.all(re["table"]["ci_low"] < re["table"]["estimate"]))
          and bool(np.all(re["table"]["estimate"] < re["table"]["ci_high"])), (re["table"], re["failures"]))
    check("sim_bootstrap with emm: a notice that the remedy is partial, with the coverage measured",
          any(w["level"] == "notice" and w["message"] == est._SIMBOOT_EMM_TEXT for w in re.get("warnings", []))
          and all(t_ in est._SIMBOOT_EMM_TEXT for t_ in ("89.4%", "91.0%", "n = 1000, 396 samples", "n = 2000, 400 samples",
                                                          "84.1% and 86.8%"))
          and "still short" in est._SIMBOOT_EMM_ACTION, re.get("warnings"))
    th_fit = re["fit"]["theta"].to_numpy() if re.get("table") is not None else None
    rt_ = safe(lambda: est.sim_bootstrap(est.emm, {**{k: v for k, v in ea.items() if k != "theta0"}, "theta": th_fit},
                                         lambda gg: gg.standard_normal(350), lambda gg: gg.standard_normal(20 * 300 + 50),
                                         B=50, seed=2, show=False))
    check("sim_bootstrap with emm and theta=: the refits fit the auxiliary model by mle from that theta",
          rt_ is not None and rt_["B_kept"] >= 48 and np.allclose(rt_["draws"], re["draws"], rtol=1e-6),
          rt_ and rt_["failures"])
    rz = safe(lambda: est.sim_bootstrap(est.emm, {**ea, "simulate": ar_sim_ignores_sigma},
                                        lambda gg: gg.standard_normal(350), lambda gg: gg.standard_normal(20 * 300 + 50),
                                        B=50, seed=2, show=False))
    check("sim_bootstrap with emm: parameters without a standard error in the original fit (sigma does not enter the "
          "simulator, so emm gives none to either) get no interval of any kind, with a warning that names them; the "
          "original fit's warnings come as warnings",
          rz is not None and bool(np.all(np.isnan(rz["intervals"].to_numpy())))
          and any(w["level"] == "warning" and "no standard error for phi, sigma (its warnings give the cause)" in w["message"]
                  and w["action"] == "do not report those estimates; act on the warnings of the original fit first"
                  for w in rz["warnings"])
          and any(w["level"] == "warning" and w["message"].startswith("the original fit has a warning")
                  for w in rz["warnings"]), rz and rz["warnings"])
    fa = re["fit"]
    asym = [w for w in fa["warnings"] if w["message"] == est._EMM_ASYM_TEXT]
    check("emm: a fit with standard errors has the notice on asymptotic intervals once, naming sim_bootstrap",
          len(asym) == 1 and asym[0]["level"] == "notice" and "estimation.sim_bootstrap(estimation.emm" in asym[0]["action"]
          and "@@" not in asym[0]["message"] + asym[0]["action"], fa["warnings"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fz = est.emm(**{**ea, "simulate": ar_sim_ignores_sigma}, show=False)
    check("emm: no such notice when no parameter has a standard error (sigma does not enter the simulator)",
          bool(np.all(np.isnan(fz["table"]["se"]))) and not any(w["message"] == est._EMM_ASYM_TEXT
                                                                 for w in fz["warnings"]), fz["warnings"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fr = est._emm(**{k: v for k, v in {**dict(theta=None, aux_score=None, sim_args=(), aux_args=(),
                                                     aux_names=None, hac_lags=None, kernel="parzen", starts=None,
                                                     alpha=0.05, show=False), **ea}.items()}, rank_test=False)
    check("emm: a refit (rank_test=False) has no rank test, standard errors and no notice",
          np.isnan(fr["rank_stat"]) and bool(np.all(np.isfinite(fr["table"]["se"])))
          and not any(w["message"] == est._EMM_ASYM_TEXT for w in fr["warnings"]), fr["warnings"])

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
