"""Tests for did_sensitivity.py (v2.10.0): honest_did and honest_did_from (Rambachan & Roth 2023), and the universal
base of causal.att_gt that feeds them. v2.10.1: the curvature test with few clusters (section (m)).

References, all by another route than the function:
- the R package HonestDiD 0.2.8 (MIT) and R did (att_gt with base_period = "universal"), run once on a notebook by
  tools/r_reference/honestdid_v2100_reference.R; numbers in tools/r_reference/output/honestdid_v2100_reference.json:
  the Medicaid example of the HonestDiD README (5 pre, 2 post; data not in the repository: only the event-study
  coefficients and their covariance), three synthetic cases and the skill's panel tests/data/did_v250_panel.csv;
- closed forms written here: under smoothness with M = 0 the FLCI is the GLS estimate of tau_1 in
  beta = tau + c t (tau_pre = 0), plus or minus z times its SE; identified sets with one post period (relative
  magnitudes: beta_1 -/+ Mbar times the largest pre-period change) and for smoothness with a linear pre-trend
  (beta_1 + beta_-1 -/+ M); one universal att_gt cell as a mean of differences;
- exact coverage of the FLCI at the worst-case violation (normal CDF), and simulated coverage of the C-LF test at
  the boundary of Delta^RM;
- scipy.stats.truncnorm (truncated normal quantile), a linear program (dual vertices).
Tolerances fixed before comparing with R (claude/scripts/v2100/m1_clf_seeds.log, development repository): FLCI
0.01 SE(theta) (the package's folded-normal quantile comes from 10^6 draws); conditional test (ARP) 1 grid step;
C-LF 3 grid steps (our ends move up to 2 steps across 20 seeds of the least-favorable critical value, and R's own
draw adds one).

Run from the repository root:  python3 tests/test_did_sensitivity.py
"""
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats

import causal
import did_sensitivity as ds

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


REF = json.loads((ROOT / "tools" / "r_reference" / "output" / "honestdid_v2100_reference.json").read_text())
MED = REF["medicaid"]
b = np.array(MED["betahat"], float)
S = np.array(MED["sigma"], float)
K, T = 5, 2
se1 = float(np.sqrt(S[K, K]))
STEP = 40 * se1 / 999                                   # the package's default grid: 1000 points in +-20 SE
Z = stats.norm.ppf(0.975)


def near(a, b, tol):
    """Absolute comparison with a stored reference (tools/validation_diffs.py measures it through this helper)."""
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    return bool(np.max(np.abs(a_ - b_)) <= tol)


def rtab(name):
    return pd.DataFrame(MED[name])


# ---------------------------------------------------------------------------------------------------------------
# 1. Replication of HonestDiD on the Medicaid example
# ---------------------------------------------------------------------------------------------------------------
check("R reference: HonestDiD version recorded and data checked by MD5",
      REF["versions"]["HonestDiD"] is not None and MED["data_md5"] == "7612ade68e5a83bf3b1be6f40ca2c45f",
      REF["versions"])
orig = MED["original"][0]
r_sd = ds.honest_did(b, S, K, T, "smoothness", M=rtab("sd_flci")["M"].tolist(), show=False)
check("original CI equals the package's constructOriginalCS (1e-12)",
      near([r_sd["original"]["lb"], r_sd["original"]["ub"]], np.ravel([orig["lb"], orig["ub"]]), 1e-12),
      (r_sd["original"], orig))
d_sd = np.max(np.abs(np.r_[r_sd["table"]["lb"] - rtab("sd_flci")["lb"], r_sd["table"]["ub"] - rtab("sd_flci")["ub"]]))
check("FLCI (smoothness) equals the package within 0.01 SE at every M (Medicaid, first post period)",
      near(np.r_[r_sd["table"]["lb"], r_sd["table"]["ub"]], np.r_[rtab("sd_flci")["lb"], rtab("sd_flci")["ub"]],
           0.01 * se1), f"max diff {d_sd:.3g}, 0.01 SE = {0.01 * se1:.3g}")
r_sd_avg = ds.honest_did(b, S, K, T, "smoothness", M=rtab("sd_flci_avg")["M"].tolist(), l_vec="average",
                         breakdown=False, show=False)
se_avg = r_sd_avg["original"]["se"]
d = np.max(np.abs(np.r_[r_sd_avg["table"]["lb"] - rtab("sd_flci_avg")["lb"],
                        r_sd_avg["table"]["ub"] - rtab("sd_flci_avg")["ub"]]))
check("FLCI for the average of the post periods equals the package within 0.01 SE", d < 0.01 * se_avg, d)
for det in MED["flci_detail"]:
    av = np.array(det["optimalVec"], float)
    lin = ds._lp(-av, ds._A_sd(K, T), np.full(2 * (K + T - 1), det["M"]))
    sv = float(np.sqrt(av @ S @ av))
    h_r = sv * ds.folded_normal_quantile(0.95, -lin.fun / sv)
    f = ds._flci(b, S, K, T, np.array([1.0, 0.0]), det["M"], 0.05)
    check(f"FLCI at M = {det['M']}: ours is never longer than the package's optimal estimator (exact half-length) and "
          "within 1e-4 of it", h_r * (1 - 1e-4) <= f["half_length"] <= h_r * (1 + 1e-9), (h_r, f["half_length"]))
    f = ds._flci(b, S, K, T, np.array([1.0, 0.0]), det["M"], 0.05)
    check(f"FLCI half-length at M = {det['M']} equals the package's optimalHalfLength (0.01 SE)",
          abs(f["half_length"] - np.ravel(det["optimalHalfLength"])[0]) < 0.01 * se1,
          (f["half_length"], det["optimalHalfLength"]))

Mb = rtab("rm_arp")["Mbar"].tolist()
r_arp = ds.honest_did(b, S, K, T, "relative_magnitude", M=Mb, hybrid="ARP", breakdown=False, show=False)
d = np.max(np.abs(np.r_[r_arp["table"]["lb"] - rtab("rm_arp")["lb"], r_arp["table"]["ub"] - rtab("rm_arp")["ub"]]))
check("conditional test (ARP, relative magnitudes) equals the package within 1 grid step at every Mbar",
      near(np.r_[r_arp["table"]["lb"], r_arp["table"]["ub"]], np.r_[rtab("rm_arp")["lb"], rtab("rm_arp")["ub"]],
           STEP * 1.0001), f"max diff {d / STEP:.2f} steps")
for gr in MED["rm_grid"]:
    grid = np.linspace(gr["grid_lb"], gr["grid_ub"], gr["n"])
    acc = ds._rm_grid_accept(b, S, K, T, np.array([1.0, 0.0]), gr["Mbar"], 0.05, "ARP", 0.005, grid, 1000, 0)
    diff = int(np.sum(acc != np.array(gr["accept_arp"], bool)))
    check(f"ARP acceptance, point by point on the package's grid (Mbar = {gr['Mbar']}): at most 2 points differ",
          diff <= 2, diff)
r_clf = ds.honest_did(b, S, K, T, "relative_magnitude", M=Mb, show=False)
d = np.max(np.abs(np.r_[r_clf["table"]["lb"] - rtab("rm_clf")["lb"], r_clf["table"]["ub"] - rtab("rm_clf")["ub"]]))
check("C-LF (relative magnitudes, the package's default) equals the package within 3 grid steps at every Mbar",
      near(np.r_[r_clf["table"]["lb"], r_clf["table"]["ub"]], np.r_[rtab("rm_clf")["lb"], rtab("rm_clf")["ub"]],
           3 * STEP * 1.0001), f"max diff {d / STEP:.2f} steps")
r_clf_avg = ds.honest_did(b, S, K, T, "relative_magnitude", M=Mb, l_vec="average", breakdown=False, show=False)
step_avg = 40 * r_clf_avg["original"]["se"] / 999
d = np.max(np.abs(np.r_[r_clf_avg["table"]["lb"] - rtab("rm_clf_avg")["lb"],
                        r_clf_avg["table"]["ub"] - rtab("rm_clf_avg")["ub"]]))
check("C-LF for the average of the post periods equals the package within 3 grid steps", d <= 3 * step_avg * 1.0001,
      d / step_avg)
rm_id = pd.DataFrame(MED["idset_rm"], columns=["Mbar", "id.lb", "id.ub"])
mine_rm = [ds.identified_set(b, K, T, "relative_magnitude", m) for m in rm_id["Mbar"]]
check("identified sets (relative magnitudes) equal the package's (1e-10)",
      near(np.ravel(mine_rm), np.ravel(np.column_stack([rm_id["id.lb"], rm_id["id.ub"]])), 1e-10), mine_rm[:2])
sd_id = pd.DataFrame(MED["idset_sd"], columns=["M", "id.lb", "id.ub"])
feas = [(m, lb, ub) for m, lb, ub in zip(sd_id["M"], sd_id["id.lb"], sd_id["id.ub"])
        if np.isfinite(ds.identified_set(b, K, T, "smoothness", m)[0])]
mine_sd = [ds.identified_set(b, K, T, "smoothness", m) for m, _, _ in feas]
check("identified sets (smoothness) equal the package's where the pre-trend is compatible (1e-10)",
      len(feas) >= 5 and near(np.ravel(mine_sd), np.ravel([(lb, ub) for _, lb, ub in feas]), 1e-10), len(feas))
check("breakdown values: Mbar between 1.9 and 2 (README: 'Mbar = 2') and M between 0.02 and 0.03 (README: '~0.03')",
      1.9 < r_clf["breakdown"]["value"] <= 2.0 and 0.02 < r_sd["breakdown"]["value"] <= 0.03,
      (r_clf["breakdown"], r_sd["breakdown"]))

# synthetic cases: other numbers of pre and post periods
for case in REF["synthetic"]:
    bb, SS = np.array(case["betahat"], float), np.array(case["sigma"], float)
    k_, t_ = int(case["n_pre"]), int(case["n_post"])
    s_ = float(np.sqrt(SS[k_, k_]))
    st_ = 40 * s_ / 999
    # M = 0 has one solution (GLS): the ends within 0.01 SE. For M > 0 the optimum can be flat: in case B the
    # package's h grid stops at an estimator whose centre differs by up to 0.016 SE, and imposing that centre costs our
    # half-length at most 2.6e-5 relative (claude/scripts/v2100/m2_flci_flat.log, development repository); there the
    # half-lengths are compared, within 0.3% (the package's folded-normal quantile comes from 10^6 draws: its reported
    # half-lengths were 0.04% to 0.12% off the exact ones, in either direction in the Medicaid example, m3_flci_same_vector.log).
    for key, lv_ in (("sd_flci", None), ("sd_flci_avg", "average")):
        ref_f = pd.DataFrame(case[key])
        rs = ds.honest_did(bb, SS, k_, t_, "smoothness", M=ref_f["M"].tolist(), l_vec=lv_, breakdown=False,
                           show=False)["table"]
        lvv = ds._lvec(lv_, t_)
        sa = float(np.sqrt(lvv @ SS[k_:, k_:] @ lvv))
        z0 = ref_f["M"] == 0
        check(f"case {case['name']} ({k_} pre, {t_} post), {key}: at M = 0 the FLCI ends within 0.01 SE",
              near(np.r_[rs.loc[z0.to_numpy(), "lb"], rs.loc[z0.to_numpy(), "ub"]],
                   np.r_[ref_f.loc[z0, "lb"], ref_f.loc[z0, "ub"]], 0.01 * sa))
        ratio = ((rs["ub"] - rs["lb"]).to_numpy() / (ref_f["ub"] - ref_f["lb"]).to_numpy())[~z0.to_numpy()]
        check(f"case {case['name']}, {key}: for M > 0 the FLCI half-length is within 0.3% of the package's",
              np.all(np.abs(ratio - 1) < 3e-3), ratio)
    ra = ds.honest_did(bb, SS, k_, t_, M=pd.DataFrame(case["rm_arp"])["Mbar"].tolist(), hybrid="ARP",
                       breakdown=False, show=False)
    ref_a = pd.DataFrame(case["rm_arp"])
    both = ra["table"]["lb"].notna() & ref_a["lb"].notna()
    dd = np.max(np.abs(np.r_[(ra["table"]["lb"] - ref_a["lb"])[both], (ra["table"]["ub"] - ref_a["ub"])[both]]))
    check(f"case {case['name']}: ARP within 1 grid step (same Mbar with an empty CI on both sides)",
          dd <= st_ * 1.0001 and (ra["table"]["lb"].isna() == ref_a["lb"].isna()).all(), dd / st_)
    rc = ds.honest_did(bb, SS, k_, t_, M=pd.DataFrame(case["rm_clf"])["Mbar"].tolist(), breakdown=False, show=False)
    ref_c = pd.DataFrame(case["rm_clf"])
    both = rc["table"]["lb"].notna() & ref_c["lb"].notna()
    dd = np.max(np.abs(np.r_[(rc["table"]["lb"] - ref_c["lb"])[both], (rc["table"]["ub"] - ref_c["ub"])[both]]))
    check(f"case {case['name']}: C-LF within 3 grid steps", dd <= 3 * st_ * 1.0001, dd / st_)

# ---------------------------------------------------------------------------------------------------------------
# 2. Closed forms and known parameters (not the implementation's formulas)
# ---------------------------------------------------------------------------------------------------------------
# (a) smoothness, M = 0: GLS of beta = tau + c*t with tau_pre = 0, t = -K..-1, 1..T
tt = np.r_[np.arange(-K, 0), np.arange(1, T + 1)]
X = np.column_stack([tt, np.r_[np.zeros(K), 1.0, np.zeros(T - 1)], np.r_[np.zeros(K + 1), np.ones(T - 1)]])
Si = np.linalg.inv(S)
V = np.linalg.inv(X.T @ Si @ X)
g = V @ X.T @ Si @ b
gls_lb, gls_ub = g[1] - Z * np.sqrt(V[1, 1]), g[1] + Z * np.sqrt(V[1, 1])
f0 = ds._flci(b, S, K, T, np.array([1.0, 0.0]), 0.0, 0.05)
check("smoothness M = 0: FLCI = GLS extrapolation of the linear pre-trend, tau_1 -/+ z SE (1e-9 relative)",
      abs(f0["lb"] - gls_lb) < 1e-9 * se1 and abs(f0["ub"] - gls_ub) < 1e-9 * se1, (f0["lb"], gls_lb, f0["ub"], gls_ub))
# (b) relative magnitudes, Mbar = 0: identified set is the point l'beta_post
for lv in (None, "average", [0.3, 0.7]):
    lo_, hi_ = ds.identified_set(b, K, T, "relative_magnitude", 0.0, lv)
    pt = float(ds._lvec(lv, T) @ b[K:])
    check(f"Mbar = 0: identified set is the point l'beta_post (l = {lv})", abs(lo_ - pt) < 1e-12 and abs(hi_ - pt) < 1e-12,
          (lo_, hi_, pt))
# (c) relative magnitudes, first post period: beta_1 -/+ Mbar * max |pre change| (delta_0 = 0)
chg = np.abs(np.diff(np.r_[b[:K], 0.0]))
for m in (0.5, 1.0, 2.0):
    lo_, hi_ = ds.identified_set(b, K, T, "relative_magnitude", m)
    check(f"Mbar = {m}: identified set of the first post period = beta_1 -/+ Mbar max|pre change| (1e-12)",
          abs(lo_ - (b[K] - m * chg.max())) < 1e-12 and abs(hi_ - (b[K] + m * chg.max())) < 1e-12)
# (d) smoothness with an exactly linear pre-trend: theta in beta_1 + beta_-1 -/+ M
bl = np.r_[0.01 * np.arange(-4, 0), 0.30, 0.45]
for m in (0.0, 0.02, 0.1):
    lo_, hi_ = ds.identified_set(bl, 4, 2, "smoothness", m)
    check(f"smoothness, linear pre-trend, M = {m}: identified set = beta_1 + beta_-1 -/+ M (1e-12)",
          abs(lo_ - (bl[4] + bl[3] - m)) < 1e-12 and abs(hi_ - (bl[4] + bl[3] + m)) < 1e-12, (lo_, hi_))
# (e) exact coverage of the FLCI at the worst-case violation
for m in (0.005, 0.02):
    f = ds._flci(b, S, K, T, np.array([1.0, 0.0]), m, 0.05)
    cover = stats.norm.cdf((f["half_length"] - f["max_bias"]) / f["sd"]) - \
        stats.norm.cdf((-f["half_length"] - f["max_bias"]) / f["sd"])
    check(f"FLCI at M = {m}: coverage at the worst-case bias is exactly 95% (1e-9)", abs(cover - 0.95) < 1e-9, cover)
    lin = ds._lp(-f["a"], ds._A_sd(K, T), np.full(2 * (K + T - 1), m))
    check(f"FLCI at M = {m}: its max_bias equals the LP max of a'delta over Delta^SD (1e-9 relative)",
          abs(-lin.fun - f["max_bias"]) < 1e-9 * max(f["max_bias"], 1e-300), (-lin.fun, f["max_bias"]))
# (f) equivariance to the units of the coefficients
for c in (1e6, 1e-6):
    rs = ds.honest_did(b * c, S * c * c, K, T, "smoothness", M=[0.0, 0.01 * c, 0.03 * c], show=False)
    check(f"smoothness: beta, sigma and M times {c:g} -> CIs times {c:g} and breakdown times {c:g} (1e-6 relative)",
          np.allclose(rs["table"]["lb"] / c, r_sd["table"]["lb"].iloc[[0, 2, 6]].to_numpy(), rtol=1e-6)
          and abs(rs["breakdown"]["value"] / c - r_sd["breakdown"]["value"]) < 1e-6 * r_sd["breakdown"]["value"] * 10,
          (rs["table"]["lb"].tolist(), rs["breakdown"]))
    rr = ds.honest_did(b * c, S * c * c, K, T, M=[0.5, 2.0], hybrid="ARP", show=False)
    ref = ds.honest_did(b, S, K, T, M=[0.5, 2.0], hybrid="ARP", show=False)
    check(f"relative magnitudes (ARP): units times {c:g} -> CIs times {c:g}, same breakdown Mbar",
          np.allclose(rr["table"][["lb", "ub"]].to_numpy() / c, ref["table"][["lb", "ub"]].to_numpy(), rtol=1e-9,
                      atol=1e-9 * se1) and rr["breakdown"]["value"] == ref["breakdown"]["value"],
          (rr["table"], ref["table"]))
# (g) nested sets: CIs widen with M
w = r_clf["table"]["ub"] - r_clf["table"]["lb"]
check("C-LF CIs never narrow as Mbar grows (allowing 2 grid steps of Monte Carlo noise)",
      np.all(np.diff(w) >= -2 * STEP), w.tolist())
w = r_sd["table"]["ub"] - r_sd["table"]["lb"]
check("FLCIs widen with M", np.all(np.diff(w) > 0))

# ---------------------------------------------------------------------------------------------------------------
# 3. Building blocks against independent routes
# ---------------------------------------------------------------------------------------------------------------
worst = 0.0
for lo_, hi_ in [(0, np.inf), (-np.inf, 0), (-1, 2), (1.5, 3), (-3, -1), (5, 9), (-9, -5), (8, np.inf),
                 (-np.inf, -8), (0.2, 0.3), (30, 31), (-31, -30), (-np.inf, np.inf)]:
    for p in (0.025, 0.5, 0.95, 0.995):
        worst = max(worst, abs(ds._norminvp(p, lo_, hi_) - stats.truncnorm.ppf(p, lo_, hi_)) /
                    max(1.0, abs(stats.truncnorm.ppf(p, lo_, hi_))))
check("truncated normal quantile equals scipy.stats.truncnorm in both tails and far out (1e-12 relative)",
      worst < 1e-12, worst)
check("folded normal quantile: at mu = 0 it is z_{1-alpha/2}; at mu = 3, Phi(c-3) - Phi(-c-3) = 0.95",
      abs(ds.folded_normal_quantile(0.95, 0.0) - Z) < 1e-12 and
      abs(stats.norm.cdf(ds.folded_normal_quantile(0.95, 3.0) - 3) - stats.norm.cdf(-ds.folded_normal_quantile(0.95, 3.0)
                                                                                     - 3) - 0.95) < 1e-12)
rng = np.random.default_rng(11)
for _ in range(3):
    Xh = rng.normal(size=(4, 2))
    Xr = np.vstack([Xh, -Xh])                       # moments come in +- pairs, so the dual is feasible
    sdr = np.tile(rng.uniform(0.5, 2, 4), 2)
    Vv = ds._dual_vertices(Xr, sdr)
    ys = rng.normal(size=(20, 8))
    lp_eta = np.array([ds._eta_lp(y_, Xr, sdr)[0] for y_ in ys])
    v_eta = np.array([ds._eta_lp(y_, Xr, sdr, Vv)[0] for y_ in ys])
    check("eta: maximum over the dual vertices equals the linear program (1e-9)", np.max(np.abs(lp_eta - v_eta)) < 1e-9,
          np.max(np.abs(lp_eta - v_eta)))
grid = np.linspace(-20 * se1, 20 * se1, 400)
a1 = ds._rm_grid_accept(b, S, K, T, np.array([1.0, 0.0]), 1.0, 0.05, "ARP", 0.005, grid, 1000, 0)
old = ds._MAX_SUBSETS
ds._MAX_SUBSETS = 0
a2 = ds._rm_grid_accept(b, S, K, T, np.array([1.0, 0.0]), 1.0, 0.05, "ARP", 0.005, grid, 1000, 0)
ds._MAX_SUBSETS = old
check("ARP acceptance with the closed-form truncation (dual vertices) equals the package's bisection by LPs",
      np.array_equal(a1, a2), int((a1 != a2).sum()))

# ---------------------------------------------------------------------------------------------------------------
# 4. Coverage at the boundary of Delta^RM (simulation, known truth)
# ---------------------------------------------------------------------------------------------------------------
# truth: tau_1 = 0.03; pre-trend with largest change d at period s; post violation delta_1 = Mbar*d (worst case)
rng = np.random.default_rng(2100)
for kk, mb in ((3, 1.0), (1, 0.5)):
    Sk = S[np.ix_(list(range(K - kk, K + T)), list(range(K - kk, K + T)))]
    d_pre = np.r_[0.006 * np.arange(-kk, 0)]
    dmax = np.max(np.abs(np.diff(np.r_[d_pre, 0.0])))
    delta = np.r_[d_pre, mb * dmax, 2 * mb * dmax]
    tau = np.r_[np.zeros(kk), 0.03, 0.03]
    cov = 0
    n_rep = 200
    for _ in range(n_rep):
        bh = rng.multivariate_normal(tau + delta, Sk)
        cov += ds._rm_accepts_zero(bh, Sk, kk, T, np.array([1.0, 0.0]), mb, 0.05, "LF", 0.005, 1000, 0, theta0=0.03)
    mc = 2 * np.sqrt(0.95 * 0.05 / n_rep)
    check(f"C-LF coverage at the boundary of Delta^RM ({kk} pre, Mbar = {mb}, {n_rep} draws) >= 95% - 2 MC SE",
          cov / n_rep >= 0.95 - mc, cov / n_rep)

# ---------------------------------------------------------------------------------------------------------------
# 5. Output contract, findings and printed text
# ---------------------------------------------------------------------------------------------------------------
check("keys of the output (Returns block)", set(r_clf) == {"table", "original", "breakdown", "theta", "used",
                                                           "warnings"})
check("table columns", list(r_clf["table"].columns) == ["M", "lb", "ub", "excludes_zero", "id_lb", "id_ub", "method",
                                                        "restriction", "open_ends"])
check("used keys (relative magnitudes)", set(r_clf["used"]) == {"restriction", "method", "hybrid", "kappa", "sims",
      "seed", "grid_points", "grid", "grids", "alpha", "l_vec", "n_pre", "n_post", "n_clusters", "pre_support",
      "eta_solver", "skill_version"})          # v2.11.3: "eta_solver" (vertices or linear programs)
# v2.10.1: the curvature test also reports its reference, the chi2 p-value and n (it had wald, df, p)
check("used keys (smoothness): the same plus pretrend_curvature", set(r_sd["used"]) == set(r_clf["used"]) | {
      "pretrend_curvature"} and set(r_sd["used"]["pretrend_curvature"]) == {"wald", "df", "p", "p_chi2", "reference",
                                                                             "n", "n_used", "support", "skipped"},
      set(r_sd["used"]))
check("breakdown keys and bracket: zero outside the CI at the lower end, inside at the upper end",
      set(r_sd["breakdown"]) >= {"value", "exists", "bracket", "note"}
      and (lambda f: f["lb"] > 0)(ds._flci(b, S, K, T, np.array([1.0, 0.0]), r_sd["breakdown"]["bracket"][0], 0.05))
      and (lambda f: f["lb"] <= 0)(ds._flci(b, S, K, T, np.array([1.0, 0.0]), r_sd["breakdown"]["bracket"][1], 0.05)))
bn = np.r_[b[:K], 0.004, 0.005]                               # an insignificant effect
rn = ds.honest_did(bn, S, K, T, "smoothness", M=[0, 0.01], show=False)
check("no breakdown when the CI already includes zero at the smallest M: exists False, value NaN, a notice",
      not rn["breakdown"]["exists"] and np.isnan(rn["breakdown"]["value"])
      and any(w_["level"] == "notice" and "already includes zero" in w_["message"] for w_ in rn["warnings"]))
r1 = ds.honest_did(np.r_[0.01, 0.2], np.diag([1e-4, 1e-4]), 1, 1, M=[0.5, 1], show=False)
check("one pre-period coefficient: the notice that Mbar rests on one change",
      any("one pre-period coefficient" in w_["message"] for w_ in r1["warnings"]))
for bad, msg in [(dict(betahat=b[:-1]), "n_pre + n_post"), (dict(restriction="linear"), "restriction must"),
                 (dict(hybrid="FLCI"), "hybrid must"), (dict(l_vec=[1, 2, 3]), "l_vec must"),
                 (dict(sigma=S + np.triu(S, 1) * 0.5), "symmetric")]:
    kw = dict(betahat=b, sigma=S, n_pre=K, n_post=T, show=False)
    kw.update(bad)
    try:
        ds.honest_did(**kw)
        check(f"refuses {list(bad)}", False)
    except ValueError as e:
        check(f"refuses {list(bad)} with the skill's message", msg in str(e), str(e))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ds.honest_did(b, S, K, T, M=[0.5, 1, 2])
    ds.honest_did(b, S, K, T, "smoothness", M=[0, 0.01, 0.03])
txt = buf.getvalue()
check("printed text names the restriction, the method, theta, the original CI, the breakdown and the meaning of Mbar/M",
      all(s_ in txt for s_ in ("relative magnitude, C-LF", "smoothness, FLCI", "theta = first post period",
                               "Under exact parallel trends", "Breakdown value: Mbar = ", "Breakdown value: M = ",
                               "Mbar = 1: the post-period violation", "M = 0: the violation is the linear")), txt)
check("printed table labels the column Mbar for relative magnitudes and M for smoothness",
      "Mbar" in txt.split("smoothness, FLCI")[0].split("relative magnitude, C-LF")[1]
      and " M " in txt.split("smoothness, FLCI")[1].splitlines()[2] + " ")

# ---------------------------------------------------------------------------------------------------------------
# 6. att_gt with the universal base, and the adapter
# ---------------------------------------------------------------------------------------------------------------
pan = pd.read_csv(ROOT / "tests" / "data" / "did_v250_panel.csv")
UNI = REF["universal_panel"]["results"]
for ctrl, rname in (("never", "nevertreated"), ("notyet", "notyettreated")):
    u = causal.att_gt(pan, "id", "t", "y", "g", control=ctrl, base_period="universal", n_boot=0, show=False)
    rg = pd.DataFrame(UNI[rname]["gt"])
    rg = rg[rg["att"].notna()].set_index(["g", "t"])["att"]
    mine = u["gt"]["att"]
    common = rg.index.intersection(mine.index)
    ref_zero = [ix for ix in rg.index if ix not in mine.index]
    check(f"att_gt universal ({ctrl}): every group-time cell equals R did::att_gt(base_period='universal') (1e-10)",
          len(common) == 27 and len(ref_zero) == 3 and near(mine.loc[common], rg.loc[common], 1e-10)
          and all(abs(rg.loc[ix]) < 1e-12 for ix in ref_zero), (len(common), ref_zero))
    rd = pd.DataFrame(UNI[rname]["dynamic"]).set_index("e")["att"]
    check(f"att_gt universal ({ctrl}): event-time effects equal R aggte(type='dynamic') (1e-10), reference e = -1 at 0",
          near(u["dynamic"]["att"].reindex(rd.index), rd, 1e-10) and u["dynamic"].loc[-1, "att"] == 0)
u = causal.att_gt(pan, "id", "t", "y", "g", control="notyet", base_period="universal", n_boot=199, seed=1,
                  show=False)
Y = pan.pivot(index="id", columns="t", values="y")
G = pan.groupby("id")["g"].first()
cf = (Y.loc[G == 6, 3] - Y.loc[G == 6, 5]).mean() - (Y.loc[G.isin([0, 8]), 3] - Y.loc[G.isin([0, 8]), 5]).mean()
check("universal cell (g = 6, t = 3, not-yet controls) equals the mean of differences written here (1e-12)",
      abs(u["gt"].loc[(6, 3), "att"] - cf) < 1e-12, (u["gt"].loc[(6, 3), "att"], cf))
Vd = u["dynamic_vcov"]
check("dynamic_vcov: symmetric, its diagonal equals the squared bootstrap SEs, the reference row is zero",
      np.allclose(Vd, Vd.T) and np.allclose(np.sqrt(np.diag(Vd)), u["dynamic"]["se"].reindex(Vd.index), rtol=1e-12)
      and np.all(Vd.loc[-1] == 0) and u["dynamic_vcov_draws"] == 199)
hu = ds.honest_did_from(u, M=[0.5, 1.0], show=False)
check("honest_did_from(att_gt universal): pre and post event times read around the reference e = -1",
      hu["used"]["event_times"]["reference"] == -1 and hu["used"]["event_times"]["pre"][-1] == -2
      and hu["used"]["event_times"]["post"][0] == 0 and abs(hu["original"]["estimate"] - u["dynamic"].loc[0, "att"]) < 1e-12)
v = causal.att_gt(pan, "id", "t", "y", "g", control="notyet", n_boot=49, show=False)
try:
    ds.honest_did_from(v, show=False)
    check("honest_did_from refuses att_gt with the varying base", False)
except ValueError as e:
    check("honest_did_from refuses att_gt with the varying base, naming base_period='universal'",
          "base_period='universal'" in str(e), str(e))
es = causal.event_study(pan.assign(ev=pan["g"].replace(0, np.nan)), "id", "t", "y", "ev", leads=3, lags=3, show=False)
try:
    ds.honest_did_from(es, show=False)
    check("honest_did_from refuses an event study with binned endpoints", False)
except ValueError as e:
    check("honest_did_from refuses an event study with binned endpoints, naming bin_endpoints=False",
          "bin_endpoints=False" in str(e), str(e))
es_short = causal.event_study(pan.assign(ev=pan["g"].replace(0, np.nan)), "id", "t", "y", "ev", leads=3, lags=3,
                              bin_endpoints=False, show=False)
rel_obs = (pan["t"] - pan["g"].replace(0, np.nan)).dropna()
L_full, R_full = int(-rel_obs.min()), int(rel_obs.max())
check("event_study returns the range of the treated units' event times (here wider than the 3/3 window)",
      tuple(es_short["event_time_range"]) == (-L_full, R_full) and (L_full > 3 or R_full > 3),
      str(es_short["event_time_range"]))
try:
    ds.honest_did_from(es_short, show=False)
    check("honest_did_from refuses an event-study window that does not cover the event times (r1 S1-1)", False)
except ValueError as e:
    check("honest_did_from refuses an event-study window that does not cover the event times, naming the leads "
          "and lags that do (r1 S1-1)", f"leads={L_full}, lags={R_full}" in str(e), str(e))
es2 = causal.event_study(pan.assign(ev=pan["g"].replace(0, np.nan)), "id", "t", "y", "ev", leads=L_full,
                         lags=R_full, bin_endpoints=False, show=False)
he = ds.honest_did_from(es2, restriction="smoothness", M=[0.0, 0.1], show=False)
cv = es2["result"].cov
check("honest_did_from(event_study): coefficients and covariance taken from the TWFE fit (first post = rel_p0)",
      abs(he["original"]["estimate"] - es2["coefs"].loc[0, "coef"]) < 1e-12
      and abs(he["original"]["se"] - np.sqrt(cv.loc["rel_p0", "rel_p0"])) < 1e-12)
ha = ds.honest_did_from(u, e="average", M=[1.0], show=False)
check("honest_did_from(e='average'): theta is the average of the post event times",
      abs(ha["original"]["estimate"] - u["dynamic"].loc[u["dynamic"].index >= 0, "att"].mean()) < 1e-12)

# ------------------------------------------------------------------ review r1 (S3-3, mutant early_chk): a date recorded late
for lag_ in (1, 2):
    rng_d = np.random.default_rng(lag_)
    rows_d = []
    for i in range(300):
        g_ = [0, 6, 8][i % 3]; a_ = rng_d.normal()
        for t_ in range(1, 11):
            rows_d.append((i, t_, g_, a_ + 0.1 * t_ + 1.0 * (g_ > 0 and t_ >= g_ - lag_) + rng_d.normal(0, 0.3)))
    dd = pd.DataFrame(rows_d, columns=["id", "t", "g", "y"])
    for bp in ("varying", "universal"):
        rd = causal.att_gt(dd, "id", "t", "y", "g", base_period=bp, n_boot=99, seed=1, show=False)
        check(f"treatment starts {lag_} period(s) before the recorded date, base_period={bp!r}: the early-effect "
              f"warning fires and suggests anticipation={lag_}",
              rd["flags"]["effect_before_date"] and any(f"anticipation={lag_} " in w for w in rd["warnings"]),
              [w[:120] for w in rd["warnings"] if "anticipation" in w])

# ------------------------------------------------------------------ review r1 (S1-2, S2-2): what the mutants showed untested
se0 = float(np.sqrt(S[K, K]))
# (a) grid widening: at Mbar = 10 the CI is wider than the default +-20 SE grid; compare with a wide grid built by hand
rw = ds.honest_did(b, S, K, T, M=[10.0], hybrid="ARP", grid_points=100, breakdown=False, show=False)
gw = np.linspace(-80 * se0, 80 * se0, 801)
aw = ds._rm_grid_accept(b, S, K, T, np.array([1.0, 0.0]), 10.0, 0.05, "ARP", 0.005, gw, 1000, 0)
step_w = 160 * se0 / 800 + 40 * se0 * 4 / 99
check("relative magnitudes, Mbar = 10: the CI goes past the default +-20 SE grid and the widened grid finds the same "
      "ends as a hand-built +-80 SE grid (within the coarser step)",
      rw["table"]["ub"].iloc[0] > 20 * se0 and not aw[0] and not aw[-1]
      and abs(rw["table"]["lb"].iloc[0] - gw[aw].min()) <= step_w and abs(rw["table"]["ub"].iloc[0] - gw[aw].max()) <= step_w
      and any("widened" in w["message"] for w in rw["warnings"]), (rw["table"].iloc[0].to_dict(), gw[aw].min(), gw[aw].max()))
# (b) an effect far outside the default grid (r1 S1-2): the grid is centred on the identified set
bb = b.copy(); bb[K] = bb[K + 1] = 30 * se0
rf = ds.honest_did(bb, S, K, T, M=[0.0, 0.5], grid_points=200, breakdown=False, show=False)
check("an effect of 30 SE: the robust CI is found (grid centred on the identified set) and at Mbar = 0 it is the "
      "original CI within one grid step; no message calls the restriction rejected",
      rf["table"]["lb"].notna().all()
      and abs(rf["table"]["lb"].iloc[0] - rf["original"]["lb"]) < 0.25 * se0
      and abs(rf["table"]["ub"].iloc[0] - rf["original"]["ub"]) < 0.25 * se0
      and not any("incompatible" in w["message"] for w in rf["warnings"]), rf["table"].to_dict("records"))
# (c) closed-form truncation points (vertices of the dual) against the package's bisection over LPs
rng_v = np.random.default_rng(4)
worst_v, n_v, mism = 0.0, 0, 0
for rep in range(15):
    K_, T_ = int(rng_v.integers(1, 4)), int(rng_v.integers(2, 4))
    nn = K_ + T_
    A_ = rng_v.normal(size=(nn, nn)); Sg = A_ @ A_.T / nn * 0.01 + np.eye(nn) * 0.002
    st = ds._rm_setup(Sg, K_, T_, np.eye(T_)[0], float(rng_v.uniform(0.2, 2)), int(rng_v.integers(-(K_ - 1), 1)),
                      bool(rng_v.integers(2)), 0.005, "ARP", 10, 0)
    rr_ = st["rows"]; X_ = st["X"][rr_]; sg_ = st["sigY"][np.ix_(rr_, rr_)]; V_ = st["V"]
    sd_ = np.sqrt(np.diag(sg_)); W_ = np.column_stack([sd_, X_])
    for _ in range(4):
        y_ = rng_v.multivariate_normal(np.zeros(len(rr_)), sg_) + rng_v.normal(0, 0.05, len(rr_))
        eta_, g_, _ = ds._eta_lp(y_, X_, sd_, V_)
        vlo_, vup_ = ds._vlo_vup_vertices(y_, g_, sg_, V_)
        sT_ = (np.eye(len(y_)) - np.outer(sg_ @ g_, g_) / float(g_ @ sg_ @ g_)) @ y_
        blo_, bup_ = ds._vlo_vup_dual(eta_, sT_, g_, sg_, W_)
        sB_ = float(np.sqrt(g_ @ sg_ @ g_))
        win = (min(-100.0, eta_ - 20 * sB_), max(100.0, eta_ + 20 * sB_))   # the package's bisection window
        for a_, c_ in ((vlo_, blo_), (vup_, bup_)):
            if np.isfinite(a_) and np.isfinite(c_):
                worst_v = max(worst_v, abs(a_ - c_)); n_v += 1
            elif np.isfinite(a_) != np.isfinite(c_) and not (np.isfinite(a_) and not win[0] <= a_ <= win[1]):
                mism += 1          # the package reports +-inf for a root outside its window: not a mismatch
check(f"vlo and vup in closed form equal the package's bisection over LPs on {n_v} truncation points (1e-8; the "
      "same infinite ends inside the package's search window)", n_v >= 60 and worst_v < 1e-8 and mism == 0, (n_v, worst_v, mism))
# (d) one post period with weight 2: theta = 2 tau, so every CI end doubles
b1, S1 = b[:K + 1], S[:K + 1, :K + 1]
r1a = ds.honest_did(b1, S1, K, 1, M=[0.0, 1.0], l_vec=[1.0], grid_points=400, breakdown=False, show=False)
r1b = ds.honest_did(b1, S1, K, 1, M=[0.0, 1.0], l_vec=[2.0], grid_points=400, breakdown=False, show=False)
st1 = 40 * se0 * 2 / 399
check("one post period, l_vec = [2]: theta is twice the coefficient and the robust CI ends double (within a grid step)",
      abs(r1b["original"]["estimate"] - 2 * b1[K]) < 1e-12
      and np.allclose(r1b["table"][["lb", "ub"]].to_numpy(), 2 * r1a["table"][["lb", "ub"]].to_numpy(), atol=2 * st1),
      (r1a["table"][["lb", "ub"]].to_numpy().tolist(), r1b["table"][["lb", "ub"]].to_numpy().tolist()))
# (e) the breakdown bracket is tight and right: zero rejected at its lower end, accepted at its upper end
bd_ = ds.honest_did(b, S, K, T, M=[0.0, 1.0, 2.0], hybrid="ARP", show=False)["breakdown"]
check("relative magnitudes: the breakdown bracket is at most 0.01 wide, zero is rejected at its lower end and "
      "accepted at its upper end", bd_["exists"] and bd_["bracket"][1] - bd_["bracket"][0] <= 0.01 + 1e-12
      and not ds._rm_accepts_zero(b, S, K, T, np.array([1.0, 0.0]), bd_["bracket"][0], 0.05, "ARP", 0.005, 1000, 0)
      and ds._rm_accepts_zero(b, S, K, T, np.array([1.0, 0.0]), bd_["bracket"][1], 0.05, "ARP", 0.005, 1000, 0), bd_)
# (f) smoothness is not nested in M (r1 S2-1): a design where zero is excluded again at larger M is reported
# design 24 of the r1 reviewer's random search (K = 3, T = 1): betahat (4), then sigma (4 x 4) row by row
x24 = np.array([-0.056565860066226104, -0.47312024754846627, 0.2061477533397668, 0.4375072202308357,
       0.004626245449669615, -0.002637420301081823, 0.000906842441285497, -0.00023636526381157062,
       -0.002637420301081823, 0.0066705083974916545, -0.0006357136385263542, -0.002404947232071361,
       0.000906842441285497, -0.0006357136385263542, 0.001800263190151826, 0.0015355603648618363,
       -0.00023636526381157062, -0.002404947232071361, 0.0015355603648618363, 0.01310661132462744])
b24, S24 = x24[:4], x24[4:].reshape(4, 4)
se24 = float(np.sqrt(S24[3, 3]))
r24 = ds.honest_did(b24, S24, 3, 1, "smoothness", M=list(np.linspace(0, se24, 8)), show=False)
msgs24 = " | ".join(w["message"] for w in r24["warnings"] if w["level"] == "warning")
# v2.10.1 (decision after review r2): the empty identified set is always a notice, with the curvature test as
# indicative only; this check expected it as a warning in v2.10.0 and was changed with that decision.
nts24 = " | ".join(w["message"] for w in r24["warnings"] if w["level"] == "notice")
check("smoothness, a design whose pre-trend bends: the non-monotone table and the re-exclusion above the breakdown "
      "are warnings; the empty identified set is a notice with the curvature test as indicative only (v2.10.1)",
      r24["table"]["id_lb"].isna().all() and not r24["breakdown"]["monotone"]
      and r24["used"]["pretrend_curvature"]["p"] < 0.05 and "identified set" not in msgs24
      and "indicative only" in nts24 and "not monotone in M" in msgs24 and "excludes zero again" in msgs24,
      msgs24[:400])

# ------------------------------------------------------------------ review r1 (S3-4, S3-7): smaller contracts
ua = causal.att_gt(pan, "id", "t", "y", "g", control="notyet", base_period="universal", anticipation=1, n_boot=99,
                   seed=1, show=False)
hua = ds.honest_did_from(ua, e="average", M=[1.0], show=False)
check("honest_did_from(e='average') with anticipation = 1: the reference is e = -2, e = -1 enters as a post period "
      "of the restriction but the average is over e >= 0 only",
      hua["used"]["event_times"]["reference"] == -2 and -1 in hua["used"]["event_times"]["post"]
      and abs(hua["original"]["estimate"] - ua["dynamic"].loc[ua["dynamic"].index >= 0, "att"].mean()) < 1e-12
      and "np.float64" not in hua["theta"], (hua["original"]["estimate"], hua["theta"]))
u0 = causal.att_gt(pan, "id", "t", "y", "g", control="notyet", base_period="universal", n_boot=0, show=False)
try:
    ds.honest_did_from(u0, show=False)
    check("honest_did_from refuses att_gt run without bootstrap draws", False)
except ValueError as e_:
    check("honest_did_from refuses att_gt run without bootstrap draws, asking for n_boot > 0",
          "n_boot > 0" in str(e_), str(e_))
try:
    ds.honest_did(b, S, K, T, M=[float("nan")], show=False)
    check("honest_did refuses a non-finite M", False)
except ValueError as e_:
    check("honest_did refuses a non-finite M with a message about M", "finite" in str(e_), str(e_))

# ------------------------------------------------------------------ review r2 (S2-1, S2-2, S2-4)
# (g) the smoothness breakdown does not depend on the user's M grid (r2 S2-1): design 66 of the r1 reviewer's search,
# whose CI includes zero only for M / SE in about [0.155, 0.385]
x66 = np.array([0.20077075273139774, -0.14496450772860975, 0.5297677233794618, 0.06714318198357543, 0.009717695738703805, -0.005245062945771877, 0.0027099455070309585, 0.00037271847001286247, -0.005245062945771877, 0.03262500999166289, 0.003415940800255659, 0.011121954116407182, 0.0027099455070309585, 0.003415940800255659, 0.002863085606489407, 0.0026664047601515713, 0.00037271847001286247, 0.011121954116407182, 0.0026664047601515713, 0.00862375152739132])
b66, S66 = x66[:4], x66[4:].reshape(4, 4)
se66 = float(np.sqrt(S66[3, 3]))
bd66 = [ds.honest_did(b66, S66, 3, 1, "smoothness", M=list(g_), show=False)["breakdown"]
        for g_ in (np.linspace(0, se66, 8), np.linspace(0, 40 * se66, 10), [0.0, 3 * se66])]
check("smoothness breakdown, design 66: the same value (0.15 to 0.16 SE, within 0.001 SE) and monotone False for "
      "the M grids [0, SE], [0, 40 SE] and {0, 3 SE}",
      all(0.15 * se66 <= d_["value"] <= 0.16 * se66 and not d_["monotone"] for d_ in bd66)
      and max(d_["value"] for d_ in bd66) - min(d_["value"] for d_ in bd66) <= 1e-3 * se66,
      [(d_["value"] / se66, d_["monotone"]) for d_ in bd66])
in_lo = ds._flci(b66, S66, 3, 1, np.array([1.0]), bd66[0]["bracket"][1], 0.05)
out_lo = ds._flci(b66, S66, 3, 1, np.array([1.0]), bd66[0]["bracket"][0], 0.05)
check("design 66: zero is inside the FLCI at the upper end of the breakdown bracket and outside at the lower end",
      in_lo["lb"] <= 0 <= in_lo["ub"] and not (out_lo["lb"] <= 0 <= out_lo["ub"]), (in_lo, out_lo))
lad_ = ds._SD_LADDER
check("the smoothness ladder is the one documented in section 6.3: from 0, step 0.025 up to 2, then x1.1, past 40",
      lad_[0] == 0 and np.all(np.diff(lad_[lad_ <= 2]) <= 0.025 + 1e-12)
      and np.all(lad_[1:][lad_[1:] > 2] / lad_[:-1][lad_[1:] > 2] <= 1.1 + 1e-12) and lad_[-1] > 40, lad_[-3:])
# (h) an empty identified set at the estimates is noise unless the pre-trend bends significantly (r2 S2-2)
rmed = ds.honest_did(b, S, K, T, "smoothness", show=False)
pre_seq = np.r_[b[:K], 0.0]
d2 = np.diff(pre_seq, n=2)
Dm = np.diff(np.eye(K + 1), n=2, axis=0)
Vd = Dm[:, :K] @ S[:K, :K] @ Dm[:, :K].T
w_ = float(d2 @ np.linalg.solve(Vd, d2))
cv_ = rmed["used"]["pretrend_curvature"]
check("Medicaid, smoothness: the identified set at the estimates is empty at every M of the default grid, the "
      "pre-trend's curvature is not significant (Wald from numpy's second differences, 1e-10) and that is a notice, "
      "not a warning", rmed["table"]["id_lb"].isna().all() and abs(cv_["wald"] - w_) < 1e-10 * max(1, w_)
      and cv_["df"] == K - 1 and cv_["p"] > 0.5
      and not any(w["level"] == "warning" and "identified set" in w["message"] for w in rmed["warnings"])
      and any(w["level"] == "notice" and "noise alone" in w["message"] for w in rmed["warnings"]), cv_)
# (i) relative magnitudes, an effect of 17 SE: the identified set +-5 SE does not fit the +-20 SE grid, so the grid
# is centred on it from the start (no widening), and the ends equal those of a hand-built dense grid
b17 = b.copy(); b17[K] = 17 * se0
r17 = ds.honest_did(b17, S, K, T, M=[0.5], hybrid="ARP", grid_points=200, breakdown=False, show=False)
g17 = np.linspace(-10 * se0, 50 * se0, 1201)
a17 = ds._rm_grid_accept(b17, S, K, T, np.array([1.0, 0.0]), 0.5, 0.05, "ARP", 0.005, g17, 1000, 0)
st17 = r17["used"]["grids"][0]["step"] + 60 * se0 / 1200
check("relative magnitudes, effect of 17 SE: the grid is centred on the identified set (notice, used['grids']), "
      "not widened, with at least 10 SE of room beyond each CI end, and the ends match a hand-built grid within a step",
      r17["used"]["grids"][0]["centred"] and r17["used"]["grids"][0]["widened"] == 0
      and r17["used"]["grids"][0]["lo"] <= r17["table"]["lb"].iloc[0] - 10 * se0
      and r17["used"]["grids"][0]["hi"] >= r17["table"]["ub"].iloc[0] + 10 * se0
      and any("centred" in w["message"] for w in r17["warnings"])
      and abs(r17["table"]["lb"].iloc[0] - g17[a17].min()) <= st17 and abs(r17["table"]["ub"].iloc[0] - g17[a17].max()) <= st17,
      (r17["table"][["lb", "ub"]].to_numpy().tolist(), g17[a17].min(), g17[a17].max(), r17["used"]["grids"]))
# (j) an event-study window short by one period on either side is refused
for lw, lg in ((L_full - 1, R_full), (L_full, R_full - 1)):
    es_ob = causal.event_study(pan.assign(ev=pan["g"].replace(0, np.nan)), "id", "t", "y", "ev", leads=lw, lags=lg,
                               bin_endpoints=False, show=False)
    try:
        ds.honest_did_from(es_ob, show=False)
        check(f"honest_did_from refuses the window leads={lw}, lags={lg} (one short of the data)", False)
    except ValueError as e_:
        check(f"honest_did_from refuses the window leads={lw}, lags={lg} (one short of the data)",
              "does not cover" in str(e_), str(e_)[:200])
# (k) the late-date check rejects at alpha/4 per cell (two cells, two-sided, alpha/2 in all): a cell at z = 2.44
# (between the alpha/4 and alpha/8 cut-offs) is flagged, one at z = 2.17 is not
def _late(seed_, eff_):
    r_ = np.random.default_rng(seed_); rows_ = []
    for i in range(150):
        g_ = [0, 6, 8][i % 3]; a_ = r_.normal()
        for t_ in range(1, 11):
            rows_.append((i, t_, g_, a_ + 0.1 * t_ + eff_ * (g_ > 0 and t_ >= g_ - 1) + r_.normal(0, 1)))
    return causal.att_gt(pd.DataFrame(rows_, columns=["id", "t", "g", "y"]), "id", "t", "y", "g",
                         base_period="universal", n_boot=99, seed=1, show=False)
for seed_, eff_ in ((11, 0.55), (2, 0.55)):
    rl = _late(seed_, eff_)
    zmax = max(abs(rl["dynamic"].loc[k, "att"] / rl["dynamic"].loc[k, "se"]) for k in (-2, -3))
    zc4 = stats.norm.ppf(1 - 0.05 / 4)
    check(f"late date, seed {seed_}: flagged exactly when max |z| of cells e = -2, -3 exceeds z(1 - alpha/4) = "
          f"{zc4:.3f} (here {zmax:.3f}, a case near the cut-off)",
          rl["flags"]["effect_before_date"] == (zmax > zc4) and abs(zmax - zc4) < 0.3, zmax)
# (l) dynamic_vcov drops bootstrap draws that miss an event time, and says so
rows_ = []
r_ = np.random.default_rng(0)
for i in range(60):
    g_ = 0 if i < 50 else (5 if i < 58 else 8)
    for t_ in range(1, 11):
        rows_.append((i, t_, g_, r_.normal() + (g_ > 0 and t_ >= g_)))
rdd = causal.att_gt(pd.DataFrame(rows_, columns=["id", "t", "g", "y"]), "id", "t", "y", "g", base_period="universal",
                    n_boot=199, seed=1, show=False)
check("att_gt universal with a cohort of 2 units: dynamic_vcov uses fewer than the 199 draws and a warning says how "
      "many", rdd["dynamic_vcov_draws"] < 199
      and any(f"uses {rdd['dynamic_vcov_draws']} of 199" in w for w in rdd["warnings"]), rdd["dynamic_vcov_draws"])

# ---------------------------------------------------------------- (m) v2.10.1: the curvature test with few clusters
# The Wald test of the pre-period second differences used a chi2(q) reference; with a covariance estimated from few
# clusters it rejected 52% of the time at 5% with 12 clusters and a linear pre-trend (1000 panels of the v2.10.0
# validation design, claude/scripts/v2101/medicao.log in the development repository). v2.10.1: Hotelling's
# W(n - q)/(q(n - 1)) ~ F(q, n - q) with n_clusters; no test when n <= q + 1; chi2 without n (sigma known).
# (m1) the reference by two routes that do not use the function's formula: (i) simulation of the exact Hotelling T^2
# (n iid normal vectors, the mean's covariance estimated by S/n), whose p-values must be uniform; (ii) the Beta form
# of T^2: T^2/(n - 1) / (1 + T^2/(n - 1)) ~ Beta(q/2, (n - q)/2).
rg_m = np.random.default_rng(101)
Km, nm = 8, 12
Lm = rg_m.normal(size=(Km, Km))
Sig_m = Lm @ Lm.T + Km * np.eye(Km)
mu_m = 0.3 + 0.05 * np.arange(Km)                       # linear in time: second differences zero (H0 true)
ph_, pc_ = [], []
for _ in range(4000):
    Z = rg_m.multivariate_normal(mu_m - (0.3 + 0.05 * Km), Sig_m, size=nm)   # the line passes 0 at the reference
    cvm = ds._curvature_test(Z.mean(axis=0), np.cov(Z, rowvar=False) / nm, Km, nm)
    ph_.append(cvm["p"])
    pc_.append(cvm["p_chi2"])
ph_, pc_ = np.array(ph_), np.array(pc_)
check("(m1) Hotelling reference: on the exact T^2 of 12 normal vectors (q = 7, 4000 draws) its p-values are uniform "
      "(5% rejection in [4%, 6%], KS p > 0.01) while the chi2's reject far more (> 30%)",
      0.04 <= (ph_ < 0.05).mean() <= 0.06 and stats.kstest(ph_, "uniform").pvalue > 0.01 and (pc_ < 0.05).mean() > 0.3,
      ((ph_ < 0.05).mean(), stats.kstest(ph_, "uniform").pvalue, (pc_ < 0.05).mean()))
cvb = ds._curvature_test(Z.mean(axis=0), np.cov(Z, rowvar=False) / nm, Km, nm)
u_ = cvb["wald"] / (nm - 1)
check("(m1) Hotelling reference: the p-value equals the Beta(q/2, (n - q)/2) tail of T^2/(n-1)/(1 + T^2/(n-1)) "
      "(1e-10), the reference is named F(7, 5) and n is 12",
      abs(cvb["p"] - stats.beta.sf(u_ / (1 + u_), 7 / 2, (nm - 7) / 2)) < 1e-10 and cvb["reference"] == "F(7, 5)"
      and cvb["n"] == 12 and cvb["df"] == 7, cvb)
# (m2) boundaries: n = q + 2 is tested, n = q + 1 is not; without n the chi2 (sigma known) is unchanged
c9 = ds._curvature_test(Z.mean(axis=0), np.cov(Z, rowvar=False) / nm, Km, 9)
c8 = ds._curvature_test(Z.mean(axis=0), np.cov(Z, rowvar=False) / nm, Km, 8)
c0 = ds._curvature_test(Z.mean(axis=0), np.cov(Z, rowvar=False) / nm, Km)
check("(m2) n = q + 2 = 9: an F(7, 2) test with a finite p; n = q + 1 = 8: no test (p NaN, no reference); without "
      "n: chi2(7), p = the chi2 tail", np.isfinite(c9["p"]) and c9["reference"] == "F(7, 2)"
      and np.isnan(c8["p"]) and c8["reference"] is None and c8["n"] == 8
      and c0["reference"] == "chi2(7)" and c0["n"] is None and c0["p"] == c0["p_chi2"]
      and abs(c0["p"] - stats.chi2.sf(c0["wald"], 7)) < 1e-12, (c9, c8, c0))
# (m3) the messages, on the design of section (h) whose pre-trend really bends (K = 3, q = 2)
def _lv(r_):
    return [(w["level"], w["message"], w["action"]) for w in r_["warnings"] if "identified set" in w["message"]]
m_none = _lv(ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False, show=False))
m_big = _lv(ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False, n_clusters=1000, show=False))
m_4 = ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False, n_clusters=4, show=False)
m_3 = _lv(ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False, n_clusters=3, show=False))
check("(m3) a bending pre-trend without n_clusters: a notice (never a warning, v2.10.1) with chi2, sigma treated as "
      "known, the test called indicative and the action to say nothing about the pre-trend's shape",
      len(m_none) == 1 and m_none[0][0] == "notice" and "chi2(2), sigma treated as known" in m_none[0][1]
      and "indicative only" in m_none[0][1] and "neither curved nor linear" in m_none[0][2], m_none)
check("(m3) with 1000 clusters: still a notice, naming the F(2, 998) reference and the clusters, not chi2",
      len(m_big) == 1 and m_big[0][0] == "notice" and "F(2, 998) reference, n = 1000 clusters" in m_big[0][1]
      and "chi2" not in m_big[0][1], m_big)
check("(m3) n = q + 2 = 4 is tested (F(2, 2)); n = q + 1 = 3 is not, and the empty set is then a notice that says "
      "the covariance of 3 clusters cannot support the test",
      m_4["used"]["pretrend_curvature"]["reference"] == "F(2, 2)" and m_4["used"]["n_clusters"] == 4
      and len(m_3) == 1 and m_3[0][0] == "notice" and "not computed" in m_3[0][1] and "n = 3 clusters" in m_3[0][1], m_3)
bad_n = []
for v_ in (1, 2.5, True, 0, "12"):
    try:
        ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False, n_clusters=v_, show=False)
    except ValueError:
        bad_n.append(v_)
check("(m3) n_clusters must be an integer >= 2: 1, 2.5, True, 0 and the string '12' are refused with ValueError "
      "(review r1 S3-7: the string gave a TypeError); 2 and 2.0 are accepted",
      bad_n == [1, 2.5, True, 0, "12"] and ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False,
                                                    n_clusters=2.0, show=False)["used"]["n_clusters"] == 2, bad_n)


# (m4) honest_did_from fills n_clusters, and the size and power of the test on the validation design: 12 states of 25
# municipalities, 2010-2022, cohorts 2015/2017/2019 and never treated, treatment effect 1 (the generator of
# claude/scripts/v2100/validacao/gera_dados.py with the seed and the pre-trend's shape as arguments). Limits fixed
# before running: power >= 8 of 40 on a strong curvature (second difference 0.2 a year; 41% in 300 panels); size
# <= 3 of 60 (review r1 S2-4: the first limit, 6, let a mutant that doubles the size pass with 5 rejections on these
# seeds; Hotelling gives 0 here, the chi2 36).
def _panel(seed, shape, n_st=12):
    rg = np.random.default_rng(seed)
    qq = n_st // 4
    rows = []
    for e in range(n_st):
        g = 2015 if e < qq else 2017 if e < 2 * qq else 2019 if e < 3 * qq else 0
        ue = rg.normal(0, 1)
        for m in range(25):
            a = rg.normal(0, 2) + ue
            for t in range(2010, 2023):
                k = t - 2010
                tr = 0.0 if not g else (0.03 * k if shape == "linear" else 0.03 * k + 0.10 * (k - 6) ** 2)
                rows.append((f"M{e:02d}{m:02d}", f"UF{e:02d}", t, g, 50 + a + 0.3 * k + rg.normal(0, 0.8) * 0.5 + tr
                             + (1.0 if g and t >= g else 0.0) + rg.normal(0, 1.2)))
    return pd.DataFrame(rows, columns=["mun", "uf", "ano", "lei", "y"])


def _curv_from(seed, shape, n_boot=199, **kw):
    r_ = causal.att_gt(_panel(seed, shape), "mun", "ano", "y", "lei", cluster="uf", n_boot=n_boot, seed=2026,
                       base_period="universal", show=False)
    return ds.honest_did_from(r_, "smoothness", M=[0.0], breakdown=False, show=False, **kw), r_


h3, r3v = _curv_from(3, "linear")
check("(m4) honest_did_from on att_gt with 12 clusters and 199 draws: n_clusters = 12 (min of clusters and draws), "
      "and where it came from is recorded", h3["used"]["n_clusters"] == 12
      and h3["used"]["n_clusters_from"].startswith("att_gt") and h3["used"]["pretrend_curvature"]["reference"] == "F(7, 5)")
h3b = ds.honest_did_from(r3v, "smoothness", M=[0.0], breakdown=False, n_clusters=30, show=False)
check("(m4) an n_clusters passed by the user wins and is recorded as such",
      h3b["used"]["n_clusters"] == 30 and h3b["used"]["n_clusters_from"] == "passed by the user")
r_nc = causal.att_gt(_panel(3, "linear"), "mun", "ano", "y", "lei", n_boot=99, seed=2026, base_period="universal",
                     show=False)
r_nc2 = causal.att_gt(_panel(3, "linear"), "mun", "ano", "y", "lei", cluster="uf", n_boot=9, seed=2026,
                      base_period="universal", show=False)
nd2 = r_nc2["dynamic_vcov_draws"]
check(f"(m4) without cluster= n is min(units, draws) = min(300, 99) = 99; with 12 clusters and 9 draws, n is the draws "
      f"that formed dynamic_vcov ({nd2}, fewer than 12)",
      ds.honest_did_from(r_nc, "smoothness", M=[0.0], breakdown=False, show=False)["used"]["n_clusters"] == 99
      and nd2 < 12 and ds.honest_did_from(r_nc2, "smoothness", M=[0.0], breakdown=False,
                                          show=False)["used"]["n_clusters"] == nd2, nd2)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ds.honest_did_from(r3v, "smoothness", M=[0.0], breakdown=False, show=True)
out3 = buf.getvalue()
check("(m4) the validation design (seed 3, linear pre-trend): the empty identified set is a NOTICE that names the "
      "F(7, 5) reference with 12 clusters and calls the test indicative; no WARNING at all, no chi2; and it claims "
      "neither a bend nor a linear pre-trend (review r3 S3-4)",
      "NOTICE: the identified set" in out3 and "F(7, 5) reference, n = 12 clusters (or units), p" in out3
      and "indicative only" in out3 and "WARNING" not in out3 and "chi2(" not in out3
      and "is linear" not in out3.replace("neither curved nor linear", "") and "bends" not in out3
      and "significant" not in out3, out3[-700:])
size_h = size_c = 0
for sd_ in range(500, 560):
    cv_s = _curv_from(sd_, "linear")[0]["used"]["pretrend_curvature"]
    size_h += cv_s["p"] < 0.05
    size_c += cv_s["p_chi2"] < 0.05
check(f"(m4) size on the validation design (linear pre-trend, 12 clusters, 60 panels): Hotelling rejects {size_h} "
      f"<= 3 times at 5% (the chi2 {size_c})", size_h <= 3 and size_c >= 15, (size_h, size_c))
pow_h, warn_rej = 0, []
for sd_ in range(600, 640):
    hq = _curv_from(sd_, "quad")[0]
    if hq["used"]["pretrend_curvature"]["p"] < 0.05:
        pow_h += 1
        warn_rej += [w["message"][:80] for w in hq["warnings"] if w["level"] == "warning"
                     and ("identified set" in w["message"] or "bend" in w["message"] or "curv" in w["message"])]
check(f"(m4) power against a strong curvature (second difference 0.2 a year, 12 clusters, 40 panels): {pow_h} >= 8",
      pow_h >= 8, pow_h)
check("(m4) through honest_did_from, the panels where the curvature test rejects still give no warning about the "
      "pre-trend (review r3 S2: a warning added in honest_did_from passed the suite)", pow_h >= 8 and not warn_rej,
      warn_rej[:3])
# (m5) event_study: n is the number of units (its covariance is clustered by unit)
pes = _panel(3, "linear")
es_ = causal.event_study(pes.assign(ev=pes["lei"].replace(0, np.nan)), "mun", "ano", "y", "ev", leads=9, lags=7,
                         bin_endpoints=False, show=False)
hes = ds.honest_did_from(es_, "smoothness", M=[0.0], breakdown=False, show=False)
check("(m5) honest_did_from on event_study: n_clusters = the 300 units, recorded as coming from the event study; "
      "the curvature result is a notice that names the covariance clustered below the level of treatment among the "
      "reasons it is indicative only (review r1 S2-2, S2-3; r2 S1, S2-2: no warning on any route)",
      hes["used"]["n_clusters"] == 300 and hes["used"]["n_clusters_from"].startswith("event_study")
      and hes["used"]["pre_support"] is None and not any(w["level"] == "warning" and "identified set" in w["message"]
                                                         for w in hes["warnings"])
      and any(w["level"] == "notice" and "clustered below the level the treatment is assigned at" in w["message"]
              for w in hes["warnings"]), (hes["used"]["n_clusters"], hes["used"]["n_clusters_from"]))

# ---------------------------------------------------------------- (m6) v2.10.1, review r1 S1: few clusters behind the
# earliest pre-period coefficients. att_gt records per event time the treated and control clusters behind its effect
# (res["dynamic_support"]); honest_did_from passes the fewest over the pre periods (pre_support); the F uses
# n_used = min(n, 4 support) and no test below 3 (measured: claude/scripts/v2101/limiar2 and holdout in the
# development repository).
# (m6a) dynamic_support against a count by hand, never and not-yet controls, with and without clusters
rows6 = []
# cohort -> units; units 0..14, cluster = unit // 3. Cohorts 3 and 7 in periods 1..8: at e = 2 only cohort 3 has a
# cell (t = 5) and cohort 7 is not yet treated then, so not-yet controls differ from never-treated ones (a design with
# cohorts 4 and 6 left the minimum on the never-treated at every e, and a mutant ignoring not-yet controls survived)
grp6 = {0: 7, 3: 5, 7: 3}
uid = 0
for g6, k6 in grp6.items():
    for _ in range(k6):
        for t6 in range(1, 9):
            rows6.append((uid, uid // 3, t6, g6, 0.1 * t6 + (1.0 if g6 and t6 >= g6 else 0.0) + 0.01 * ((uid * 7 + t6) % 5)))
        uid += 1
d6 = pd.DataFrame(rows6, columns=["id", "cl", "t", "g", "y"])
G6 = d6.groupby("id")["g"].first()
CL6 = d6.groupby("id")["cl"].first()
def _hand(e, control, by_cl, universal=True):
    gs = [g for g in (3, 7) if 1 <= g + e <= 8 and (universal and g + e != g - 1 or not universal)]
    lab = CL6 if by_cl else pd.Series(G6.index, index=G6.index)
    tr = lab[G6.isin(gs)].nunique()
    cts = []
    for g in gs:
        t = g + e
        b = g - 1 if (universal or t >= g) else t - 1
        cg = (G6 == 0) if control == "never" else ((G6 == 0) | (G6 > max(t, b))) & (G6 != g)
        cts.append(lab[cg].nunique())
    return tr, min(cts)
ok6 = []
for control in ("never", "notyet"):
    for by_cl in (True, False):
        r6 = causal.att_gt(d6, "id", "t", "y", "g", control=control, n_boot=0, base_period="universal",
                           cluster="cl" if by_cl else None, show=False)
        sp = r6["dynamic_support"]
        for e in sp.index:
            ok6.append(tuple(sp.loc[e, ["treated", "control"]]) == _hand(e, control, by_cl))
r6n = causal.att_gt(d6, "id", "t", "y", "g", control="notyet", n_boot=0, base_period="universal", show=False)
r6v = causal.att_gt(d6, "id", "t", "y", "g", control="never", n_boot=0, base_period="universal", show=False)
check("(m6a) att_gt's dynamic_support equals a count by hand of the treated and control clusters (or units) behind "
      "each event time, with never and not-yet-treated controls; at e = 2 the not-yet controls add cohort 7's 3 units",
      len(ok6) > 20 and all(ok6) and r6n["dynamic_support"].loc[2, "control"] == 10
      and r6v["dynamic_support"].loc[2, "control"] == 7, ok6)
# (m6b) the review's case: 20 states, cohorts 2015 (6), 2017 (6), 2019 (1), never treated (7), linear pre-trend,
# seed 2: the F with all 20 clusters gave a false 'bend significantly' warning (p = 0.011)
def _panel6(seed, cnt):
    rg = np.random.default_rng(seed)
    coh = sum([[g] * c for g, c in zip((2015, 2017, 2019, 0), cnt)], [])
    rows = []
    for e, g in enumerate(coh):
        ue = rg.normal(0, 1)
        for m in range(25):
            a = rg.normal(0, 2) + ue
            for t in range(2010, 2023):
                k = t - 2010
                rows.append((f"M{e:02d}{m:02d}", f"UF{e:02d}", t, g, 50 + a + 0.3 * k + rg.normal(0, 0.8) * 0.5
                             + (0.03 * k if g else 0.0) + (1.0 if g and t >= g else 0.0) + rg.normal(0, 1.2)))
    return pd.DataFrame(rows, columns=["mun", "uf", "ano", "lei", "y"])
r6b = causal.att_gt(_panel6(2, [6, 6, 1, 7]), "mun", "ano", "y", "lei", cluster="uf", n_boot=199, seed=2026,
                    base_period="universal", show=False)
h6b = ds.honest_did_from(r6b, "smoothness", M=[0.0], breakdown=False, show=False)
c6b = h6b["used"]["pretrend_curvature"]
check("(m6b) the review's case (one state in the 2019 cohort): pre_support 1, the curvature is not computed (skipped "
      "'support') and the empty identified set is a notice that says why",
      h6b["used"]["pre_support"] == 1 and c6b["skipped"] == "support" and np.isnan(c6b["p"])
      and not any(w["level"] == "warning" and "identified set" in w["message"] for w in h6b["warnings"])
      and any(w["level"] == "notice" and "rests on only 1 treated or control" in w["message"] for w in h6b["warnings"]),
      c6b)
# review r2 S2-5 (mutant B): the support passed by honest_did_from comes from the control side too (few never-treated
# states, the worst case of r1: 76%)
r6c = causal.att_gt(_panel6(2, [6, 6, 6, 2]), "mun", "ano", "y", "lei", cluster="uf", n_boot=199, seed=2026,
                    base_period="universal", show=False)
h6c = ds.honest_did_from(r6c, "smoothness", M=[0.0], breakdown=False, show=False)
check("(m6b) two never-treated states: pre_support = 2 from the control side (the treated side has 6 or more), the "
      "test is not computed", h6c["used"]["pre_support"] == 2
      and int(r6c["dynamic_support"]["treated"].min()) >= 6
      and h6c["used"]["pretrend_curvature"]["skipped"] == "support", h6c["used"]["pretrend_curvature"])
# (m6c) boundaries of the support rule, on fixed inputs (the reference does not depend on the coefficients)
bb, SS = np.array([.1, .2, .4, .3, .2, .1, 0, .05]), np.eye(8) * .01
c2_ = ds._curvature_test(bb, SS, 8, 20, 2)
c3_ = ds._curvature_test(bb, SS, 8, 20, 3)
c5_ = ds._curvature_test(bb, SS, 8, 20, 5)
c6_ = ds._curvature_test(bb, SS, 8, 30, 6)
c12_5 = ds._curvature_test(bb, SS, 8, 12, 5)
check("(m6c) support 2: not tested; support 3 with 20 clusters: n_used = 12, F(7, 5); support 5: n_used = 20 (not "
      "cut), F(7, 13); support 6 with 30 clusters: n_used 24, F(7, 17); n_used never exceeds n (12 clusters, support "
      "5: 12, review r2 mutant A); the Beta form of each p (1e-10)",
      c2_["skipped"] == "support" and c3_["n_used"] == 12 and c3_["reference"] == "F(7, 5)"
      and c12_5["n_used"] == 12 and c12_5["reference"] == "F(7, 5)"
      and c5_["n_used"] == 20 and c5_["reference"] == "F(7, 13)" and c6_["n_used"] == 24
      and all(abs(c_["p"] - stats.beta.sf((c_["wald"] / (c_["n_used"] - 1)) / (1 + c_["wald"] / (c_["n_used"] - 1)),
                                          3.5, (c_["n_used"] - 7) / 2)) < 1e-10 for c_ in (c3_, c5_, c6_)),
      (c2_, c3_, c5_, c6_))
m_cut = _lv(ds.honest_did(b24, S24, 3, 1, "smoothness", M=[0.0], breakdown=False, n_clusters=1000, pre_support=5,
                          show=False))
bq, Sq = np.array([.1, .3, .2]), np.eye(3) * .01                 # K = 3, q = 2: n_used = min(20, 4 s)
cq2 = ds._curvature_test(bq, Sq, 3, 20, 2)
cq3 = ds._curvature_test(bq, Sq, 3, 20, 3)
check("(m6c) the floor of 3 binds on its own with few restrictions (q = 2): support 2 would give n_used = 8 > q + 1, "
      "and is still not tested; support 3 is (n_used 12, F(2, 10))",
      cq2["skipped"] == "support" and np.isnan(cq2["p"]) and cq3["skipped"] is None and cq3["reference"] == "F(2, 10)",
      (cq2, cq3))
check("(m6c) a cut n is said in the message (n = 20 of 1000, cut to 4 times the 5 clusters behind the earliest "
      "coefficients)", len(m_cut) == 1 and "n = 20 clusters (or units) of 1000, cut to 4 times the 5" in m_cut[0][1],
      m_cut)
# (m6d) review r2 S3-6: pre_support without n_clusters is recorded but cannot cut a chi2 (no n to cut): said in used
c_ns = ds._curvature_test(bb, SS, 8, None, 2)
check("(m6d) pre_support without n_clusters: chi2 (sigma treated as known), support recorded, not skipped",
      c_ns["reference"] == "chi2(7)" and c_ns["support"] == 2 and c_ns["skipped"] is None, c_ns)

# (m7) review r3 S3-3: dynamic_support with anticipation and the varying base, against an oracle that does not use the
# code's rule: add noise to one unit's outcome and see which group-time cells move; a unit behind a cell is treated
# when it belongs to that cohort, a control otherwise (event time of a cell from res["gt"]).
def _oracle_support(d, kw, by_cl):
    base_ = causal.att_gt(d, "id", "t", "y", "g", n_boot=0, show=False, **kw)["gt"]
    G_ = d.groupby("id")["g"].first()
    lab = d.groupby("id")["cl"].first() if by_cl else pd.Series(G_.index, index=G_.index)
    rg_o = np.random.default_rng(7)
    behind = {c: set() for c in base_.index}
    for u in G_.index:
        d2 = d.copy()
        m_ = d2["id"] == u
        d2.loc[m_, "y"] = d2.loc[m_, "y"] + rg_o.normal(0, 1, int(m_.sum()))
        a2 = causal.att_gt(d2, "id", "t", "y", "g", n_boot=0, show=False, **kw)["gt"]["att"]
        for c in base_.index:
            if abs(a2.loc[c] - base_.loc[c, "att"]) > 1e-9:
                behind[c].add(u)
    rows_o = {}
    for e, grp in base_.groupby("e"):
        tr = set().union(*({lab[u] for u in behind[c] if G_[u] == c[0]} for c in grp.index))
        cts = [len({lab[u] for u in behind[c] if G_[u] != c[0]}) for c in grp.index]
        rows_o[e] = (len(tr), min(cts))
    return rows_o
rows7 = []
for uid7 in range(18):
    g7 = 0 if uid7 < 6 else (4 if uid7 < 11 else (6 if uid7 < 15 else 8))
    for t7 in range(1, 10):
        rows7.append((uid7, uid7 // 3, t7, g7, 0.1 * t7 + (1.0 if g7 and t7 >= g7 else 0.0)
                      + 0.01 * ((uid7 * 13 + t7 * 7) % 11)))
d7 = pd.DataFrame(rows7, columns=["id", "cl", "t", "g", "y"])
bad7 = []
for kw7 in ({"control": "notyet", "anticipation": 1, "base_period": "universal"},
            {"control": "notyet", "anticipation": 0, "base_period": "varying"},
            {"control": "notyet", "anticipation": 1, "base_period": "varying"},
            {"control": "never", "anticipation": 2, "base_period": "universal"}):
    for by_cl in (False, True):
        kk = dict(kw7, cluster="cl") if by_cl else kw7
        sp7 = causal.att_gt(d7, "id", "t", "y", "g", n_boot=0, show=False, **kk)["dynamic_support"]
        orc = _oracle_support(d7, kk, by_cl)
        for e in sp7.index:
            if tuple(int(v) for v in sp7.loc[e, ["treated", "control"]]) != orc.get(e):
                bad7.append((str(kw7), by_cl, int(e), tuple(sp7.loc[e]), orc.get(e)))
check("(m7) dynamic_support equals an oracle that perturbs each unit (anticipation 1 and 2, varying and universal "
      "bases, never and not-yet controls, units and clusters)", not bad7, bad7[:4])

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
