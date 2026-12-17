"""v2.12.13: the constant-variance fit of garch_fit (_const_fit) refines nu (t) and eta (skewed t) by the profile
likelihood after arch's starts, and the GARCH and GJR get the nested start from both the refined and the unrefined fit.

References (independent of arch and of this code; claude/scripts/v21213 of the development repository):
- R 4.6.2 on notebook 1 (r/ref_v21213.R, r/ref_v21213.log): for the t, a profile in nu (optimize over log nu in
  [2.05, 500], optim over location and log scale with dt); for Hansen's skewed t, sgt::dsgt with p = 2, q = eta/2
  (equal to Hansen's density written by hand in review r3 of v2.12.9 at 21 points to 12 decimals), a profile in eta
  in [2.05, 300]. The CSVs given to R were generated on the notebook by the generator below and have the SHA-256
  checked here.
- The Python profile of review r3 of v2.12.9 (EM + Nelder-Mead over scipy.stats.t; Hansen's density by hand) gave the
  same maxima to 1e-6 (series_teste.log).
The two series are the worst of the baseline measurement (mede_base.py, 301 series): arch's starts alone stopped 0.111
(t) and 0.095 (skewed t) below the maximum.

Run from the repository root:  python3 tests/test_v21213.py
"""
import hashlib
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)

import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


def series(spec, df, k, n=20000):
    """The k-th series (0-based) of the measurement family "v21213:<spec>": 0.03 + 1.2 z, z standardized t(df) or
    normal (df None). numpy's Generator, no LAPACK: the same draws on every platform."""
    g = np.random.default_rng(zlib.crc32(("v21213:" + spec).encode()))
    for _ in range(k + 1):
        z = g.standard_normal(n) if df is None else g.standard_t(df, n) / np.sqrt(df / (df - 2))
        x = 0.03 + 1.2 * z
    return x


def csv_sha(x):
    return hashlib.sha256(("x\n" + "".join(f"{v:.17g}\n" for v in x)).encode()).hexdigest()


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def guarded(f, *a, **k):
    """f(*a, **k), or the exception as a value (a check that reads it then fails with FAIL, not a traceback)."""
    try:
        return quiet(f, *a, **k)
    except Exception as e:  # noqa: BLE001
        return e


def starts_only(x, mean, dist):
    """_const_fit with the refinement switched off: arch's starts (since review r2 also the one from the sample moments)."""
    real = vol._refine_shape
    vol._refine_shape = lambda am, best, key, *a: best
    try:
        return guarded(vol._const_fit, x, mean, dist)
    finally:
        vol._refine_shape = real


def v12_fit(x, mean, dist):
    """v2.12.12's constant fit, by arch directly: the default start and nu (eta) at 499, 30, 100, 200 (299, 30, 100)."""
    from arch import arch_model as _am
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_ = _am(x, mean=mean, vol="Constant", dist=dist)
        fs = [m_.fit(disp="off", show_warning=False)]
        k_ = "nu" if dist == "t" else "eta"
        for v0 in ((499.0, 30.0, 100.0, 200.0) if dist == "t" else (299.0, 30.0, 100.0)):
            p_ = fs[0].params.copy()
            p_[k_] = v0
            fs.append(m_.fit(disp="off", show_warning=False, starting_values=p_.to_numpy(float)))
    return max((f for f in fs if int(f.convergence_flag) == 0), key=lambda f: float(f.loglikelihood))


# ------------------------------------------------------------------ 1. the two series against R
R_T60, R_SKN = -32114.602698, -31896.554749          # r/ref_v21213.log (profile; nu 78.648, eta 172.16)
x60 = series("t:t60:20000:Constant", 60.0, 4)
xsk = series("skewt:normal:20000:Constant", None, 3)
check("the series are the ones given to R (SHA-256 of the CSV text, 17 significant digits, LF)",
      csv_sha(x60) == "1f31f8359a752595d965488f39ca5d95a7f2ddb4d57c7608dc5c98379d48a9c8"
      and csv_sha(xsk) == "bcea922fe19561f27eeacfe6c5c34543dea16a63ae3aaad2c65b23b329f363f5",
      (csv_sha(x60), csv_sha(xsk)))
c60, csk = guarded(vol._const_fit, x60, "Constant", "t"), guarded(vol._const_fit, xsk, "Constant", "skewt")
o60, osk = starts_only(x60, "Constant", "t"), starts_only(xsk, "Constant", "skewt")
llf = lambda f: float(f.loglikelihood) if hasattr(f, "loglikelihood") else np.nan  # noqa: E731
# where arch's starts alone stop depends on arch's version (0.111 and 0.095 below with arch 9.0; with 7.2, the
# minimum, 0.0006 and 0.04): the check holds the refined fit to R's maximum, and arch's starts at or below it
check("t, n 20000 (data t(60)): _const_fit reaches R's profile maximum within 1e-3 (arch's starts alone stopped 0.111 "
      "below it in the measurement, arch 9.0), never below arch's starts",
      abs(llf(c60) - R_T60) < 1e-3 and llf(o60) <= llf(c60) + 1e-9, (llf(c60), llf(o60), R_T60))
check("skewed t, n 20000 (normal data): _const_fit reaches R's profile maximum (sgt) within 1e-3 (arch's starts alone "
      "stopped 0.095 below it in the measurement, arch 9.0), never below arch's starts",
      abs(llf(csk) - R_SKN) < 1e-3 and llf(osk) <= llf(csk) + 1e-9, (llf(csk), llf(osk), R_SKN))
check("the refined nu and eta are inside arch's bounds and near R's (78.648 and 172.16, within 2: the likelihood is "
      "flat there)", hasattr(c60, "params") and hasattr(csk, "params")
      and 2.05 <= float(c60.params["nu"]) <= 500 and abs(float(c60.params["nu"]) - 78.648) < 2
      and 2.05 <= float(csk.params["eta"]) <= 300 and abs(float(csk.params["eta"]) - 172.16) < 2,
      (getattr(c60, "params", None), getattr(csk, "params", None)))
o60_12, osk_12 = v12_fit(x60, "Constant", "t"), v12_fit(xsk, "Constant", "skewt")
check("the refined fit keeps v2.12.12's fit as .unrefined (the second nested start; review r2 triage: not the best "
      "unrefined one), by arch directly",
      getattr(c60, "unrefined", None) is not None and abs(llf(c60.unrefined) - llf(o60_12)) < 1e-9
      and getattr(csk, "unrefined", None) is not None and abs(llf(csk.unrefined) - llf(osk_12)) < 1e-9,
      (llf(getattr(c60, "unrefined", None)), llf(o60_12), llf(getattr(csk, "unrefined", None)), llf(osk_12)))

check("on these series arch's refit from the refined point reaches it (as in all 412 series of M1): an arch result, "
      "not _RefinedConst", type(c60).__name__ == "ARCHModelResult" and type(csk).__name__ == "ARCHModelResult",
      (type(c60).__name__, type(csk).__name__))


def hansen_rvs(eta, lam, n, g):
    """Hansen's skewed t by construction (review r3 of v2.12.9): b z + a = -(1 - lambda)|T| with probability
    (1 - lambda)/2, else (1 + lambda)|T|, T a t(eta) scaled to variance 1."""
    from scipy import special
    T = np.abs(g.standard_t(eta, n)) * np.sqrt((eta - 2) / eta)
    neg = g.random(n) < (1 - lam) / 2
    u = np.where(neg, -(1 - lam) * T, (1 + lam) * T)
    lc = special.gammaln((eta + 1) / 2) - special.gammaln(eta / 2) - 0.5 * np.log(np.pi * (eta - 2))
    a = 4 * lam * np.exp(lc) * (eta - 2) / (eta - 1)
    return (u - a) / np.sqrt(1 + 3 * lam ** 2 - a ** 2)


gl = np.random.default_rng(zlib.crc32(b"v21213:lam"))
for _ in range(7):
    xl = 0.03 + 1.2 * hansen_rvs(150.0, -0.6, 5000, gl)
R_LAM = -7661.059072      # r/ref_lam.log (sgt; eta 124.29, lambda -0.598); the Python profile of r3 gives the same
cl, ol = guarded(vol._const_fit, xl, "Constant", "skewt"), starts_only(xl, "Constant", "skewt")
check("skewed t with a strong skew (data Hansen eta 150, lambda -0.6, n 5000): with |lambda| about 0.6 the refinement "
      "reaches R's maximum within 1e-4 (arch's starts alone stopped 0.0139 below it with arch 9.0), never below them",
      csv_sha(xl) == "c9393b8642c23f0ab2be88c356f8caaecf8f7fa9b84e0a1285b0f968e89600a6"
      and abs(llf(cl) - R_LAM) < 1e-4 and llf(ol) <= llf(cl) + 1e-9, (llf(cl), llf(ol), csv_sha(xl)))
# arch's skewed t constant fit stopped at its bound |lambda| = 1 (mede_lambda1.py: 1 to 5 of 20 series with |lambda|
# of 0.9 or more, up to 150 below the maximum; a defect older than this release); the refinement starts lambda within
# |0.95|, since from atanh(0.999999) = 7.25 the profile did not move
g93 = np.random.default_rng(zlib.crc32(b"v21213:busca_lambda"))
for e_, l_, k_ in ((150.0, -0.9, 4), (150.0, -0.95, 4), (80.0, 0.93, 2)):
    for _ in range(k_):
        x93 = 0.03 + 1.2 * hansen_rvs(e_, l_, 3000, g93)
R_L93 = -4269.966904     # r/ref_lam93.log (sgt; eta 116.79, lambda 0.921); the Python profile of r3 gives the same
c93, o93 = guarded(vol._const_fit, x93, "Constant", "skewt"), starts_only(x93, "Constant", "skewt")
# where arch's starts stop depends on the platform (lambda = 1, 94 below, with arch 9.0 on Linux; 0.0045 below on
# Windows and Python 3.14 in the CI): the check holds the refined fit to R's maximum, and the refinement is run from a
# point at lambda = 1 made by hand (arch's .fix there), which every platform starts from
check("skewed t with lambda 0.93 (n 3000): the refined fit reaches R's maximum within 1e-3 with lambda inside (-1, 1), "
      "never below arch's starts",
      csv_sha(x93) == "6ee8ac3e5c727f90038eccd25963f07d9d6928dcd4e5cb2636424fe88aca137f"
      and abs(llf(c93) - R_L93) < 1e-3 and hasattr(c93, "params") and abs(float(c93.params["lambda"])) < 0.99
      and llf(o93) <= llf(c93) + 1e-9, (llf(c93), llf(o93), getattr(o93, "params", None)))
from arch import arch_model as _am93  # noqa: E402

m93 = _am93(x93, mean="Constant", vol="Constant", dist="skewt")
p93 = pd.Series({"mu": 0.11, "sigma2": 2.09, "eta": 10.0, "lambda": 1.0})   # where arch 9.0 stopped (caso_lambda1.log)
f93 = quiet(m93.fix, p93.to_numpy())
r93 = guarded(vol._refine_shape, m93, f93, "eta")
check("from a constant skewed t fit at lambda = 1 (made by hand, more than 90 below R's maximum), the refinement "
      "reaches the maximum within 1e-3 (lambda starts within |0.95|; from atanh(0.999999) it did not move)",
      R_L93 - float(f93.loglikelihood) > 90 and abs(llf(r93) - R_L93) < 1e-3,
      (float(f93.loglikelihood), llf(r93)))
# equivariance in the scale: llf(c x) = llf(x) - n ln c, so R's maximum carries over (sigma2 far from 1 both ways)
eq = {c_: guarded(vol._const_fit, c_ * x60, "Constant", "t") for c_ in (0.25, 4.0)}
check("the refinement is equivariant in the scale: on 0.25 x and 4 x (sigma2 0.09 and 23) _const_fit reaches R's "
      "maximum minus n ln c within 1e-3",
      all(abs(llf(f) - (R_T60 - len(x60) * np.log(c_))) < 1e-3 for c_, f in eq.items()),
      {c_: llf(f) - (R_T60 - len(x60) * np.log(c_)) for c_, f in eq.items()})

# a profile that does not get above arch's best start returns that start (the same object): the inner optimiser is
# made to report a point 0.5 away (in mean and log sigma2) and 10 below it
import scipy.optimize as _so  # noqa: E402

_real_minimize = _so.minimize


class _Low:
    def __init__(self, fun, x):
        self.fun, self.x = fun, x


x3 = x60[:3000]
o3 = starts_only(x3, "Constant", "t")
_rs = vol._refine_shape


def _low_refine(am, best, key, *a):   # only inside the refinement: arch's own fit (7.2 uses scipy's minimize) is untouched
    _so.minimize = lambda f, x0, args=(), **k: _Low(-llf(o3) + 10.0, np.asarray(x0, float) + 0.5)   # a worse point
    try:
        return _rs(am, best, key)
    finally:
        _so.minimize = _real_minimize


vol._refine_shape = _low_refine
try:
    c3 = guarded(vol._const_fit, x3, "Constant", "t")
finally:
    vol._refine_shape = _rs
    _so.minimize = _real_minimize
check("a profile below arch's best start is not taken: the best start is returned unchanged (no .unrefined)",
      hasattr(c3, "loglikelihood") and abs(llf(c3) - llf(o3)) < 1e-12 and getattr(c3, "unrefined", None) is None,
      c3)

# ------------------------------------------------------------------ 2. properties on every platform
rng = np.random.default_rng(21213)
higher, same_obj, n_ser = [], [], 0
for dist, z in (("t", lambda: rng.standard_t(6, 800) / np.sqrt(1.5)), ("t", lambda: rng.standard_normal(1500)),
                ("skewt", lambda: rng.standard_normal(1200)), ("t", lambda: rng.standard_t(4, 300) / np.sqrt(2.0))):
    for _ in range(3):
        x = 0.1 + 0.9 * z()
        a, b = guarded(vol._const_fit, x, "Constant", dist), starts_only(x, "Constant", dist)
        n_ser += 1
        higher.append(llf(a) >= llf(b) - 1e-9)
        same_obj.append(getattr(a, "unrefined", None) is None or llf(a) > llf(a.unrefined))
check(f"the refined fit is never below arch's best start, and it carries .unrefined only when it is higher ({n_ser} "
      "series: t(6), normal and t(4) data with t errors, normal data with skewed t errors)",
      all(higher) and all(same_obj), (higher, same_obj))
xn = 0.1 + 0.9 * rng.standard_normal(600)
cn = guarded(vol._const_fit, xn, "Constant", "normal")
check("normal errors: no shape parameter, nothing refined (no .unrefined), the closed-form maximum",
      getattr(cn, "unrefined", "absent") in ("absent", None)
      and abs(llf(cn) + len(xn) / 2 * (np.log(2 * np.pi * np.mean((xn - xn.mean()) ** 2)) + 1)) < 1e-6 * len(xn),
      llf(cn))
cz = guarded(vol._const_fit, x60[:5000], "Zero", "t")
check("mean 'Zero': refined too (no mean parameter in the profile), at least arch's best start",
      hasattr(cz, "params") and "mu" not in cz.params.index
      and llf(cz) >= llf(starts_only(x60[:5000], "Zero", "t")) - 1e-9, getattr(cz, "params", cz))

# a failure inside the refinement returns arch's best fit (the same object)
calls = []


def _boom(am, best, key, *a):
    calls.append(key)
    am.resids = None          # the first use inside raises TypeError
    return _real_refine(am, best, key)


_real_refine = vol._refine_shape
vol._refine_shape = _boom
try:
    cb_ = guarded(vol._const_fit, x60[:3000], "Constant", "t")
finally:
    vol._refine_shape = _real_refine
check("an exception inside the refinement returns arch's best start, unchanged (no .unrefined)",
      calls == ["nu"] and hasattr(cb_, "loglikelihood")
      and abs(llf(cb_) - llf(starts_only(x60[:3000], "Constant", "t"))) < 1e-9
      and getattr(cb_, "unrefined", None) is None, (calls, cb_))

# D2: when arch's refit from the refined point does not reach it, arch's .fix() at the refined point is returned
real_tol = vol._REFIT_TOL
vol._REFIT_TOL = -np.inf          # no refit is ever accepted
try:
    cf_ = guarded(vol._const_fit, x60, "Constant", "t")
    gf_ = guarded(vol.garch_fit, pd.Series(x60[:4000]), vol="garch", dist="t", show=False)
finally:
    vol._REFIT_TOL = real_tol
check("D2: a refit that does not reach the refined point gives _RefinedConst: convergence_flag 0, the refined "
      "log-likelihood (R's maximum within 1e-3), arch's fixed result underneath, the unrefined fit kept",
      type(cf_).__name__ == "_RefinedConst" and int(cf_.convergence_flag) == 0 and abs(llf(cf_) - R_T60) < 1e-3
      and type(cf_._fixed).__name__ == "ARCHModelFixedResult" and cf_.unrefined is not None, cf_)
check("garch_fit runs on a _RefinedConst nested model: const_llf finite, 5 starts (both nested starts; review r1, S3-6), "
      "7 since v2.12.16 when arch's default stopped below the nested model (beta 0.5 and 0.9 again, on the nested fit)",
      isinstance(gf_, dict) and gf_.get("const_llf") is not None and np.isfinite(gf_["const_llf"])
      and gf_["starts"]["tried"] in (5, 7), gf_ if not isinstance(gf_, dict) else gf_.get("starts"))

# ------------------------------------------------------------------ 3. the two nested starts of garch_fit
seen = []
_orig_msf = vol._multi_start_fit


def _rec(am, v_, x_, nested=None, nested_alt=None, **kw):
    seen.append((nested, nested_alt))
    return _orig_msf(am, v_, x_, nested, nested_alt, **kw)


vol._multi_start_fit = _rec
try:
    g60 = guarded(vol.garch_fit, pd.Series(x60), vol="garch", dist="t", show=False)
finally:
    vol._multi_start_fit = _orig_msf
n_, a_ = seen[-1] if seen else (None, None)
check("garch_fit passes the refined constant fit as the nested model and v2.12.12's as nested_alt; 5 starts, or 7 "
      "since v2.12.16 when arch's default stopped below the nested model (it does with arch 7.2, not with arch 9.0)",
      isinstance(g60, dict) and n_ is not None and a_ is not None and abs(llf(n_) - R_T60) < 1e-3
      and abs(llf(a_) - llf(o60_12)) < 1e-9 and g60["starts"]["tried"] in (5, 7),
      g60 if not isinstance(g60, dict) else g60["starts"])
check("const_llf of garch_fit is the refined one (R's maximum within 1e-3, in the units of r)",
      isinstance(g60, dict) and abs(g60["const_llf"] - R_T60) < 1e-3, g60 if not isinstance(g60, dict) else g60["const_llf"])

# the starting values of the two nested starts (captured; the nested model is a fake with known parameters)
from arch import arch_model  # noqa: E402

xs = x60[:2000]
am_ = arch_model(xs, vol="GARCH", p=1, q=1, dist="t")
sv_ = []
_fit0 = am_.fit


def _cap(*a, **k):
    sv_.append(k.get("starting_values"))
    return _fit0(*a, **k)


am_.fit = _cap


class _Fake:
    def __init__(self, mu, s2, nu, llf_):
        self.params = pd.Series({"mu": mu, "sigma2": s2, "nu": nu})
        self.loglikelihood, self.convergence_flag = llf_, 0


fa, fb = _Fake(0.03, 1.44, 78.6, -1e9), _Fake(0.031, 1.45, 100.0, -1e9)
quiet(vol._multi_start_fit, am_, "garch", xs, nested=fa, nested_alt=fb)
check("the two nested starts: mu and nu of each constant fit, omega = 0.98 sigma2, alpha = beta = 0.01; the refined "
      "one first, then the unrefined one (the last two of 5 starts)",
      len(sv_) == 5 and sv_[3] is not None and sv_[4] is not None
      and np.allclose(sv_[3], [0.03, 0.98 * 1.44, 0.01, 0.01, 78.6]) and np.allclose(sv_[4], [0.031, 0.98 * 1.45, 0.01, 0.01, 100.0]),
      sv_)
sv_.clear()
quiet(vol._multi_start_fit, am_, "garch", xs, nested=fa, nested_alt=None)
check("without nested_alt (nothing was refined): 4 starts, as in v2.12.12", len(sv_) == 4, len(sv_))

# the series of M3 where the refined start alone fell below the v2.12.12 fit (m3b.py, caso_warning_m3.log)
g37 = np.random.default_rng(zlib.crc32(b"m3:iid:garch:skewt:20000"))
for _ in range(38):
    r37 = 0.03 + 1.2 * g37.standard_normal(20000)
f37 = guarded(vol.garch_fit, pd.Series(r37), vol="garch", dist="skewt", show=False)
# whether the refinement moves eta on this series depends on where arch's own constant fit stopped, which differs
# between platforms (CI of 50ae4c9, Python 3.13 latest: it did not move, 4 starts, and the GARCH stopped at
# -31913.3428 there, as v2.12.12 does on that platform): the v2.12.12 fit of this container is required only when the
# refinement moved eta (5 starts); the two nested starts themselves are checked above with fake fits
_w37 = isinstance(f37, dict) and any("constant-variance model with the same mean" in str(w) for w in f37["warnings"])
check("the GARCH-skewed t of M3's series 37 (n 20000): with the refinement moving eta (5 starts) it is not below the "
      "v2.12.12 fit of this container (-31913.304790; from the refined nested start alone it stopped 0.042 lower), and "
      "on every platform it is not below const_llf by more than 0.001 without the WARNING",
      isinstance(f37, dict) and (f37["starts"]["tried"] == 4 or f37["llf"] >= -31913.304790 - 1e-3)
      and (_w37 or f37["llf"] >= f37["const_llf"] - 1e-3),
      f37 if not isinstance(f37, dict) else (f37["llf"], f37["const_llf"], f37["starts"]))

# ------------------------------------------------------------------ 3b. review r1 of v2.12.13
gb = np.random.default_rng(zlib.crc32(b"rev21213r1:lamb:80.0:0.97:1000"))
for _ in range(4):
    xb3 = 0.03 + 1.2 * hansen_rvs(80.0, 0.97, 1000, gb)
gb4 = np.random.default_rng(zlib.crc32(b"rev21213r1:lamb:80.0:-0.99:3000"))
for _ in range(5):
    xb4 = 0.03 + 1.2 * hansen_rvs(80.0, -0.99, 3000, gb4)
# references: the reviewer's joint maximisation in a closed box (Hansen's density by hand, many starts; scripts
# rev1/ref_box.py), its point evaluated by arch's .fix (rev1/lam_verify.log; mede_r1_lam.py, r1lam_*.log)
cb3, cb4 = guarded(vol._const_fit, xb3, "Constant", "skewt"), guarded(vol._const_fit, xb4, "Constant", "skewt")
check("review r1, S2-1: lambda 0.97 (n 1000) and -0.99 (n 3000): the refined fit is within 1e-3 of the reference "
      "(-1443.709422 and -4156.369663; the inner search from one start stopped 0.045 below the first, lambda without "
      "tanh 1.5 below the second)",
      abs(llf(cb3) + 1443.709422) < 1e-3 and abs(llf(cb4) + 4156.369663) < 1e-3, (llf(cb3), llf(cb4)))
gn = np.random.default_rng(zlib.crc32(b"v21213:r1lam:80.0:0.98:1000"))
for _ in range(3):
    xn = 0.03 + 1.2 * hansen_rvs(80.0, 0.98, 1000, gn)
gnn = guarded(vol.garch_fit, pd.Series(xn), vol="garch", dist="skewt", show=False)
gsk = guarded(vol.garch_fit, pd.Series(xsk[:3000]), vol="garch", dist="skewt", show=False)
_nt = "NOTICE: the constant-variance model with skewed t errors has lambda = "
check("review r1, S2-1 (user decision): with the constant skewed t at |lambda| >= 0.97 a NOTICE says its maximum is not "
      "reliably found there (0.66) and how to read the LR; none with lambda near 0",
      isinstance(gnn, dict) and sum(str(w).startswith(_nt) for w in gnn["warnings"]) == 1
      and any("up to 0.66 below it" in str(w) and "that is not a bound" in str(w)
              and "nor an LR against constant variance" in str(w) for w in gnn["warnings"])
      and isinstance(gsk, dict) and not any(str(w).startswith(_nt) for w in gsk["warnings"]),
      gnn if not isinstance(gnn, dict) else gnn["warnings"])
check("the NOTICE's edge is 0.97 (mede_110_r3.py: all 37 series more than 1e-3 below with |lambda| 0.97 to 0.999; "
      "mede_notice_r3.py: none of 175 with |lambda| of 0.9 to 0.95, n 1000 and 3000)", vol._LAMBDA_EDGE == 0.97)
# eta has its own bounds: on normal data the skewed t's eta goes to its bound of 300 (nu's is 500)
xe = 0.03 + 1.2 * np.random.default_rng(zlib.crc32(b"v21213:eta300")).standard_normal(5000)
ce = guarded(vol._const_fit, xe, "Constant", "skewt")
check("review r1, S3-4: on normal data the refined eta stays within arch's bound for eta (300), not nu's (500)",
      hasattr(ce, "params") and float(ce.params["eta"]) <= 300.0, getattr(ce, "params", ce))


# review r1, S3-3: the switch below the nested model uses the refined nested fit, not nested_alt (fake fits)
class _FF:
    def __init__(self, llf_, names):
        self.loglikelihood, self.convergence_flag = llf_, 0
        self.params = pd.Series(np.ones(len(names)), index=names)


_nm = ["mu", "omega", "alpha[1]", "beta[1]", "nu"]


class _FAm:
    def __init__(self):
        self.n = 0

    def fit(self, *a, **k):
        self.n += 1
        return _FF(-100.0 if self.n == 1 else -99.99, _nm)    # the default, then every start 0.01 higher


_ref = type("R", (), {"params": pd.Series({"mu": 0.0, "sigma2": 1.0, "nu": 8.0}), "loglikelihood": -99.5,
                      "convergence_flag": 0})()
_alt = type("A", (), {"params": pd.Series({"mu": 0.0, "sigma2": 1.0, "nu": 9.0}), "loglikelihood": -101.0,
                      "convergence_flag": 0})()
_res, _inf = quiet(vol._multi_start_fit, _FAm(), "garch", np.ones(10), nested=_ref, nested_alt=_alt)
check("review r1, S3-3: the default (-100) kept by the 0.05 rule is below the refined nested model (-99.5): the higher "
      "start is kept (-99.99); the unrefined one (-101) does not decide that",
      _res.loglikelihood == -99.99 and _inf["below_nested_switch"] and _inf["tried"] == 5, _inf)


# review r1, S3-3: a converged refit 0.01 below the refined point is not taken (_REFIT_TOL is 1e-6)
class _Shift:
    def __init__(self, r_, d):
        self._r, self.loglikelihood = r_, float(r_.loglikelihood) + d

    def __getattr__(self, k):
        return getattr(self._r, k)


def _am_low_refit(*a, **k):
    m = _am_real(*a, **k)
    if k.get("vol") == "Constant":
        f0, cnt = m.fit, [0]

        def _f(*aa, **kk):
            cnt[0] += 1
            r_ = f0(*aa, **kk)
            return _Shift(r_, -0.01) if cnt[0] > 5 else r_     # after arch's five starts: the refits
        m.fit = _f
    return m


import arch as _arch  # noqa: E402

_am_real = _arch.arch_model
_arch.arch_model = _am_low_refit
try:
    cl_ = guarded(vol._const_fit, x60, "Constant", "t")
finally:
    _arch.arch_model = _am_real
check("review r1, S3-3: arch's refits 0.01 below the refined point give _RefinedConst at it (R's maximum within 1e-3)",
      type(cl_).__name__ == "_RefinedConst" and abs(llf(cl_) - R_T60) < 1e-3, (type(cl_).__name__, llf(cl_)))

# ------------------------------------------------------------------ 3c. review r2 of v2.12.13
# S2-2: arch's constant skewed t ran off to mu about 1e12 from every start (Hansen eta 8, lambda 0.94, n 500); the
# start from the sample moments reaches the maximum (the reviewer's reference: -668.688733, arch's .fix at his point)
g22 = np.random.default_rng(zlib.crc32("rev21213r2:lam09:('sk', 8, 0.94, 500):skewt:Constant".encode()))
for _ in range(7):
    x22 = 0.03 + 1.2 * hansen_rvs(8.0, 0.94, 500, g22)
c22 = guarded(vol._const_fit, x22, "Constant", "skewt")
check("review r2, S2-2: where arch's constant skewed t ran off to mu about 1e12 (13,245 below), the start from the sample "
      "moments brings _const_fit within 0.05 of the reviewer's maximum (-668.688733; 0.0015 here, 0.032 on the CI's Python "
      "3.14), mu of the order of the data, |lambda| at 0.97 or more (the NOTICE's region, where the gap is not bounded)",
      hasattr(c22, "params") and abs(llf(c22) + 668.688733) < 0.05 and abs(float(c22.params["mu"])) < 10
      and abs(float(c22.params["lambda"])) >= 0.97,
      (llf(c22), getattr(c22, "params", None)))
o22_12 = v12_fit(x22, "Constant", "skewt")
check("review r2 triage: a fit returned that is not v2.12.12's keeps v2.12.12's (the best before the start from the "
      "sample moments, by arch directly; the run-off one with arch 9.0 here, not in the CI) as .unrefined, the second "
      "nested start", abs(llf(getattr(c22, "unrefined", None) or c22) - llf(o22_12)) < 1e-9,
      (llf(getattr(c22, "unrefined", None)), llf(c22), llf(o22_12)))
u22 = starts_only(x22, "Constant", "skewt")    # the refinement off: the start from the sample moments decides alone
check("review r2 triage: with the refinement off, a fit from the sample moments above v2.12.12's still keeps v2.12.12's "
      "as .unrefined (where they are the same, nothing to keep)",
      abs(llf(u22) - llf(o22_12)) < 1e-9 or abs(llf(getattr(u22, "unrefined", None)) - llf(o22_12)) < 1e-9,
      (llf(u22), llf(getattr(u22, "unrefined", None)), llf(o22_12)))
# review r3 of v2.12.13
import arch.univariate.base as _ab  # noqa: E402

_fit_real = _ab.ARCHModel.fit


def _sv_calls(x, mean, raise_on_moments=False):
    """_const_fit with arch's fit recorded: the starting values of each call (None for the default start)."""
    calls = []

    def rec(self, *a, **k):
        sv = k.get("starting_values")
        calls.append(None if sv is None else np.asarray(sv, float).copy())
        if raise_on_moments and sv is not None and len(calls) == 5:
            raise RuntimeError("moments start")
        return _fit_real(self, *a, **k)
    _ab.ARCHModel.fit = rec
    try:
        out = guarded(vol._const_fit, x, mean, "skewt")
    finally:
        _ab.ARCHModel.fit = _fit_real
    return out, calls


ok_mom = {}
for mean_, k_mean in (("Constant", 1), ("Zero", 0), ("AR", 1)):
    _, cl = _sv_calls(x22, mean_)
    sv = cl[4] if len(cl) > 4 else None     # the 5th fit: default start, eta 299, 30, 100, then the moments
    want = ([float(np.mean(x22))] if k_mean else []) + [float(np.var(x22)) if k_mean else float(np.mean(x22 ** 2)),
                                                         10.0, 0.0]
    ok_mom[mean_] = sv is not None and np.allclose(sv, want, rtol=0, atol=1e-12)
check("review r3, S3-3: the start from the sample moments, recorded: the constant ('mu', or 'Const' with mean 'AR') at "
      "mean(x), sigma2 var(x) (mean(x**2) with mean 'Zero'), eta 10, lambda 0", all(ok_mom.values()), ok_mom)
# (a) of the triage: the refinement from v2.12.12's fit too, when it is not the best; the first refinement crippled
_outs = []
_rs_a = vol._refine_shape


def _rs_first_off(am_, best_, key_, lam_hint=0.0):
    o_ = best_ if not _outs else _rs_a(am_, best_, key_, lam_hint)
    _outs.append(o_)
    return o_


g_a = np.random.default_rng(zlib.crc32(b"rev21213r3:div:15.0:0.97:250"))
for _ in range(2):
    x_a = 0.03 + 1.2 * hansen_rvs(15.0, 0.97, 250, g_a)   # review r3's S2-1 series: interior best, maximum at lambda 1
vol._refine_shape = _rs_first_off
try:
    c_a = guarded(vol._const_fit, x_a, "Constant", "skewt")
finally:
    vol._refine_shape = _rs_a
check("review r3, S2-1 (a): when v2.12.12's fit is not the best one it is refined too, and the higher result is "
      "returned (the first refinement switched off; one call only where the two fits coincide, as in the CI)",
      len(_outs) == 1 or (len(_outs) == 2 and abs(llf(c_a) - max(llf(o_) for o_ in _outs)) < 1e-9),
      ([llf(o_) for o_ in _outs], llf(c_a)))
# review r4 (S2-1, S3-2): the hint and the refinement from v2.12.12's fit with fake fits, on every platform. arch's five
# constant fits are replaced by fixed results: default (lambda 0.5, -100), eta 299 (0.9, -200), eta 30 (0.99, not
# converged, -50), eta 100 (0.6, -110), moments (-0.97, -90). The best is the moments fit, v2.12.12's the default one,
# and the hint must be 0.97 (in size, converged fits only, the moments fit included).


class _FakeRes:
    def __init__(self, lam, llf_, flag=0):
        self.params = pd.Series({"mu": 0.0, "sigma2": 1.0, "eta": 8.0, "lambda": lam})
        self.loglikelihood, self.convergence_flag = llf_, flag


_fakes = [_FakeRes(0.5, -100.0), _FakeRes(0.9, -200.0), _FakeRes(0.99, -50.0, 1), _FakeRes(0.6, -110.0),
          _FakeRes(-0.97, -90.0)]
_n_fit, _rs_calls = [0], []


def _fake_fit(self, *a, **k):
    _n_fit[0] += 1
    return _fakes[_n_fit[0] - 1]


def _fake_rs(am_, best_, key_, lam_hint=0.0):
    out_ = _FakeRes(float(best_.params["lambda"]), -80.0 if best_ is _fakes[4] else -70.0)
    _rs_calls.append((best_, lam_hint, out_))
    return out_


_rs_keep = vol._refine_shape
_ab.ARCHModel.fit, vol._refine_shape = _fake_fit, _fake_rs
try:
    c_fake = guarded(vol._const_fit, x22, "Constant", "skewt")
finally:
    _ab.ARCHModel.fit, vol._refine_shape = _fit_real, _rs_keep
check("review r4, S2-1 and S3-2 (fake fits): the refinement runs from the best fit and then from v2.12.12's, both with "
      "the hint 0.97 (the largest |lambda| of the converged fits, in size, the moments one included, the unconverged "
      "0.99 left out); the higher result is returned and keeps v2.12.12's fit as .unrefined",
      len(_rs_calls) == 2 and _rs_calls[0][0] is _fakes[4] and _rs_calls[1][0] is _fakes[0]
      and all(abs(h_ - 0.97) < 1e-12 for _, h_, _ in _rs_calls) and c_fake is _rs_calls[1][2]
      and getattr(c_fake, "unrefined", None) is _fakes[0],
      [(round(float(b_.params["lambda"]), 2), h_, o_.loglikelihood) for b_, h_, o_ in _rs_calls])
c_ex, cl_ex = _sv_calls(x22, "Constant", raise_on_moments=True)
check("review r3, S3-2: a failure of the fit from the sample moments keeps v2.12.12's fits (_const_fit is not None, at "
      "least v2.12.12's fit)", hasattr(c_ex, "loglikelihood") and llf(c_ex) >= llf(o22_12) - 1e-9 and len(cl_ex) >= 5,
      (c_ex, llf(o22_12)))
c_ar = guarded(vol._const_fit, x22, "AR", "skewt")
check("review r3, S3-1: with mean 'AR' (the constant is 'Const') the run-off series of review r2 is fitted like with "
      "'Constant' (within 0.05 of the reviewer's maximum, -668.688733)",
      hasattr(c_ar, "params") and abs(llf(c_ar) + 668.688733) < 0.05 and abs(float(c_ar.params["Const"])) < 10,
      (llf(c_ar), getattr(c_ar, "params", None)))
# S2-1: the three series of review r3 (the reviewer's seeds; his maxima by ref_mine and ref_box, evaluated by arch's .fix)
ok_r3 = {}
for (eta_, lam_, n_, k_, pfx), ref_ in (((15.0, 0.97, 250, 1, "div"), -328.7286), ((10.0, 0.95, 250, 9, "trap"), -345.9872),
                                        ((8.0, 0.94, 250, 15, "div"), -320.0342)):
    g_ = np.random.default_rng(zlib.crc32(f"rev21213r3:{pfx}:{eta_}:{lam_}:{n_}".encode()))
    for _ in range(k_ + 1):
        xr = 0.03 + 1.2 * hansen_rvs(eta_, lam_, n_, g_)
    cr = guarded(vol._const_fit, xr, "Constant", "skewt")
    gr = guarded(vol.garch_fit, pd.Series(xr), vol="garch", dist="skewt", show=False)
    ok_r3[f"{eta_}:{lam_}:{k_}"] = (llf(cr) >= ref_ - 0.01, isinstance(gr, dict) and (
        gr["llf"] >= gr["const_llf"] - 1e-3 or any(str(w).startswith("WARNING: this fit") for w in gr["warnings"])))
check("review r3, S2-1: n 250, where the best start was interior (lambda about 0.88) and the maximum at lambda = 1 up to "
      "1.30 higher, _const_fit reaches the reviewer's maximum within 0.01, and garch_fit is not below const_llf by more "
      "than 0.001 without the WARNING", all(all(v) for v in ok_r3.values()), ok_r3)
# the hint passed to the refinement: the largest |lambda| of arch's converged constant fits (recorded), not only the best's
_res_h, _hints = [], []
_rs_real = vol._refine_shape


def _rec_fit(self, *a, **k):
    r_ = _fit_real(self, *a, **k)
    _res_h.append(r_)
    return r_


def _rec_rs(am_, best_, key_, lam_hint=0.0):
    _hints.append((float(best_.params["lambda"]), lam_hint, len(_res_h)))
    return _rs_real(am_, best_, key_, lam_hint)


_ab.ARCHModel.fit, vol._refine_shape = _rec_fit, _rec_rs
try:
    guarded(vol._const_fit, xr, "Constant", "skewt")   # the last series of review r3's S2-1
finally:
    _ab.ARCHModel.fit, vol._refine_shape = _fit_real, _rs_real
_conv = [abs(float(r_.params["lambda"])) for r_ in _res_h[:_hints[0][2]] if int(r_.convergence_flag) == 0
         and np.isfinite(r_.loglikelihood)] if _hints else []
check("review r3, S2-1: the refinement gets as hint the largest |lambda| of arch's converged constant fits (every call "
      "of _refine_shape)", bool(_hints) and all(abs(h_ - max(_conv)) < 1e-12 for _, h_, _ in _hints)
      and max(_conv) >= max(abs(b_) for b_, _, _ in _hints), (_hints, _conv))
# S2-3: arch's other names for the same errors
gsx = {d: guarded(vol.garch_fit, pd.Series(x93), vol="garch", dist=d, show=False) for d in ("skewstudent", "SkewT")}
check("review r2, S2-3: dist='skewstudent' and 'SkewT' get the refined const_llf too (R's maximum within 1e-3; before, "
      "94.7 below and an LR of 191.6 instead of 2.4)",
      all(isinstance(g_, dict) and abs(g_["const_llf"] - R_L93) < 1e-3 for g_ in gsx.values()),
      {d: (g_["const_llf"] if isinstance(g_, dict) else g_) for d, g_ in gsx.items()})
c60s = guarded(vol._const_fit, x60, "Constant", "studentst")
check("review r2, S2-3: dist='studentst' is refined like 't' (R's maximum within 1e-3)",
      abs(llf(c60s) - R_T60) < 1e-3, llf(c60s))
# S3-4: what the refinement passes to L-BFGS-B, recorded (independent of where an optimiser stops)
_rmin = _so.minimize


def _record(am_, fit_, hint=0.0):
    """The inner L-BFGS-B calls of one refinement: (start, shape, options, solution, objective), in order."""
    calls = []

    def rec(f, x0, args=(), **k):
        o = _rmin(f, x0, args=args, **k)
        calls.append((np.asarray(x0, float).copy(), float(args[0]), dict(k.get("options") or {}),
                      np.asarray(o.x, float).copy(), float(o.fun)))
        return o
    _so.minimize = rec
    try:
        guarded(vol._refine_shape, am_, fit_, "eta", hint)
    finally:
        _so.minimize = _rmin
    return calls


def _groups(calls, opts):
    """The profile evaluations of the search with these options: [(shape, [calls])], in order."""
    out = []
    for c in calls:
        if c[2] != opts:
            continue
        if out and out[-1][0] == c[1]:
            out[-1][1].append(c)
        else:
            out.append((c[1], [c]))
    return out


def _lam0(g):
    return [round(float(np.tanh(c[0][-1])), 6) for c in g[1]]


def _neighbour_ok(groups, k_fixed):
    """From the second evaluation on, the start after the fixed ones is the solution at the nearest log(shape) evaluated."""
    seen = {}
    for u, cs in groups:
        if seen:
            near = min(seen, key=lambda v: abs(np.log(v) - np.log(u)))
            if len(cs) != k_fixed + 1 or not np.allclose(cs[k_fixed][0], seen[near]):
                return False
        elif len(cs) != k_fixed:
            return False
        fin = [c for c in cs if np.isfinite(c[4])]
        seen[u] = min(fin, key=lambda c: c[4])[3]
    return True


_IN = {"ftol": 1e-12, "gtol": 1e-8}
# lambda = 1 (the fit made by hand; arch's 1 is clipped to 0.95), lambda = -0.95 (the data mirrored) and lambda = 0.85
m93n = _am93(-x93, mean="Constant", vol="Constant", dist="skewt")
fits_s34 = {"1": (m93, f93), "-0.95": (m93n, quiet(m93n.fix, np.array([-0.11, 2.09, 10.0, -0.95]))),
            "0.85": (m93, quiet(m93.fix, np.array([0.11, 2.09, 10.0, 0.85]))),
            "0.7": (m93, quiet(m93.fix, np.array([0.11, 2.09, 10.0, 0.7]))),
            "0.8": (m93, quiet(m93.fix, np.array([0.11, 2.09, 10.0, 0.8]))),
            "0.7999": (m93, quiet(m93.fix, np.array([0.11, 2.09, 10.0, 0.7999])))}
recs = {k_: _record(*v_) for k_, v_ in fits_s34.items()}
recs["0.7 hint 0.85"] = _record(*fits_s34["0.7"], 0.85)   # review r3: another converged fit had |lambda| 0.85
ok_s34 = {}
for nm, (first, k_fixed, single) in {"1": ([0.95, 0.99], 2, True), "-0.95": ([-0.95, -0.99], 2, True),
                                     "0.85": ([0.85, 0.99], 2, True), "0.7": ([0.7], 1, False),
                                     "0.7 hint 0.85": ([0.7, 0.99], 2, True), "0.8": ([0.8, 0.99], 2, True),
                                     "0.7999": ([0.7999], 1, False)}.items():
    gi = _groups(recs[nm], _IN)
    g0 = _groups(recs[nm], {})
    ok_s34[nm] = (len(gi) > 3 and all(_lam0(g)[:k_fixed] == first for g in gi) and _neighbour_ok(gi, k_fixed)
                  and (all(len(g[1]) == 1 and _lam0(g) == first[:1] for g in g0) and len(g0) > 3 if single else not g0)
                  and len(recs[nm]) == sum(len(g[1]) for g in gi + g0))
check("review r2, S3-4 and review r3, S2-1: the inner search starts from arch's point (lambda clipped to 0.95 in size) "
      "and, when |lambda| of this fit or of another converged one (the hint) is 0.8 or more, then from lambda = 0.99 with "
      "its sign; from the second shape on, also from the solution at the nearest log(shape) evaluated; ftol 1e-12 and "
      "gtol 1e-8; then the single-start search of review r1 runs too, with scipy's defaults (lambda 1, -0.95, 0.85; "
      "0.7 without and with a hint of 0.85; the edge _STRONG_LAMBDA = 0.8 from 0.8 and 0.7999, review r4)",
      all(ok_s34.values()), ok_s34)
best_s34 = {k_: (llf(guarded(vol._refine_shape, *v_, "eta")), -min(c[4] for c in recs[k_] if np.isfinite(c[4])))
            for k_, v_ in fits_s34.items()}
check("review r2, S3-2: the refined fit is the best point the two searches reached (arch's .fix chooses between them), "
      "never below it", all(r_ >= m_ - 1e-6 for r_, m_ in best_s34.values()), best_s34)
_io_real = vol._INNER_OPTS
vol._INNER_OPTS = {"maxiter": 1}    # the first search crippled: the second (scipy's defaults) must be the one returned
try:
    rec_cr = _record(m93, f93)
    r_cr = guarded(vol._refine_shape, m93, f93, "eta")
finally:
    vol._INNER_OPTS = _io_real
m_cr = [-min(c[4] for c in rec_cr if c[2] == o_ and np.isfinite(c[4])) for o_ in ({"maxiter": 1}, {})]
check("review r2, S3-2: with the first search crippled (one iteration), the refinement returns the second search's "
      "point (arch's .fix decides between them)", m_cr[1] > m_cr[0] + 1e-3 and llf(r_cr) >= m_cr[1] - 1e-6,
      (m_cr, llf(r_cr)))
check("review r2, S2-3: _const_fit itself takes 'SkewT' (any case) and refines it (R's maximum within 1e-3)",
      abs(llf(guarded(vol._const_fit, x93, "Constant", "SkewT")) - R_L93) < 1e-3)


def _cf_lam(lam):
    """_const_fit with the lambda of its result set to lam (the fit kept as it is), to put the NOTICE on its edge."""
    real = vol._const_fit

    def f(x, mean, dist):
        r = real(x, mean, dist)
        if r is not None and "lambda" in r.params.index:
            r = _Shift(r, 0.0)
            r.params = r._r.params.copy()
            r.params["lambda"] = lam
        return r
    return real, f


for lam_, want, vv in ((0.97, True, "garch"), (-0.97, True, "garch"), (0.9699999, False, "garch"), (0.97, True, "gjr")):
    real_cf, vol._const_fit = _cf_lam(lam_)
    try:
        g_ = guarded(vol.garch_fit, pd.Series(xsk[:3000]), vol=vv, dist="skewt", show=False)
    finally:
        vol._const_fit = real_cf
    check(f"the NOTICE's edge: lambda {lam_} of the constant fit {'gives' if want else 'does not give'} it ({vv})",
          isinstance(g_, dict) and any(str(w).startswith(_nt) for w in g_["warnings"]) == want)
ir_full = read("econometrics/references/interpretation-rules.md")
check("review r2, S2-1: the rule's three sentences on const_llf are whole, once, with no tail of the old sentence",
      ir_full.count("`const_llf` is refined by the profile likelihood since v2.12.13: ") == 1
      and ir_full.count("is not to be used.") == 1 and "not to be used.9" not in ir_full
      and ir_full.count("so a small negative LR without the WARNING") == 1
      and "(up to 0.66 below in the measurement, n 1000 and 3000; not a bound)" in ir_full)

# ------------------------------------------------------------------ 4. version, texts, the rest of the package
import json  # noqa: E402
import reporting  # noqa: E402

mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.13 — ", 1)[1].split("\n## v2.12.12 — ", 1)[0] if "## v2.12.13 — " in cl else ""
newest = cl.split("\n## ")[1].split(" — ")[0] if "\n## " in cl else ""
check("version 2.12.13 or later in reporting.py and the marketplace; the v2.12.13 entry of the CHANGELOG exists, before "
      "v2.12.12's", tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 13)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 13) and entry != ""
      and cl.index("## v2.12.13 — ") < cl.index("## v2.12.12 — "), (reporting.SKILL_VERSION, mk["version"], newest))
_cw = ("56 of 301", "0.111", "0.095", "47 of 190", "up to 210 below", "within 6.6e-5", "in 412 series", "within 2.7e-5",
       "25 of 620", "7,280 series in 38 cells", "197 higher", "up to 0.083", "0.5% to 77.5%", "29% to 50%", "0.0015 below",
       "0.0030 below", "in 37, more than 0.05 in 17, up to 0.66", "in all 37", "in 87 of the 110", "none of 175",
       "none of 320", "up to 12 of 20", "4 of 7,280 series (up to 1.55", "945 strongly skewed series")
check("the CHANGELOG entry gives the measured numbers (counted, each once where it is one claim), those of the triage of "
      "reviews r2 and r3 included (37, 17 and 0.66 near |lambda| = 1; the NOTICE in 37, 87 of 110, none of 175 and of 320, up to "
      "12 of 20; 945 series of review r3; 4 of 7,280 below v2.12.12 before the second nested start was v2.12.12's fit)",
      all(entry.count(w) == 1 for w in _cw), [w for w in _cw if entry.count(w) != 1])
ir = read("econometrics/references/interpretation-rules.md")
check("the v2.12.9 rule says const_llf is refined since v2.12.13, with the measured range, and that a const_llf of "
      "v2.12.9 to v2.12.12 on a skewed t with |lambda| of 0.9 or more is not to be used; the old 0.023 and 0.037 are gone "
      "from it", ir.count("refined by the profile likelihood since v2.12.13") == 1
      and all(w in ir for w in ("within 6.6e-5 of an independent maximum in 412 series", "2.7e-5 in 210 with |lambda| of 0.6 to 0.97 (n 1000 and 3000)", "up to 0.66 below", "does not settle `const_llf` either", "up to 0.26 below", "a NOTICE says so",
                                "up to 0.111 below with n 20000", "up to 210 below", "|lambda| is 0.9 or more",
                                "is not to be used", "more than 0.001 below `const_llf`"))
      and "0.037 with n 20000" not in ir and "up to 0.023 in the measurement" not in ir)
gdoc, cdoc = " ".join(vol.garch_fit.__doc__.split()), " ".join(vol._const_fit.__doc__.split())
check("garch_fit's docstring: the refined nested model, the two nested starts (5 when nu or eta moved), 25 of 620, the "
      "comparison with v2.12.12 (7,280 series, 197 higher, 0.5% to 77.5%, 0% to 0.5%, 2 WARNINGs and 4, 0.0015 and 0.0030) "
      "and the time; the old 'so a deficit under that is not caught' is gone",
      all(gdoc.count(w) == 1 for w in ("Refined nested model (v2.12.13)", "5 starts for 'garch' and 'gjr'", "25 of 620",
                                        "7,280 series", "197 higher", "0.5% to 77.5%", "0% to 0.5% with ARCH",
                                        "0.0015 below", "0.0030 below", "29% to 50% more time", "0.111 with n 20000", "up to 0.66 below"))
      and "so a deficit under that is not caught" not in gdoc)
check("_const_fit's docstring: 2 of 301 more than 0.05 below (0.111, 0.095), 56 more than 1e-3, |lambda| = 1 up to 210 "
      "below in 47 of 190, lambda within |0.95|, 6.6e-5 in 412 series, 2.7e-5 in the 210 skewed ones, .unrefined",
      all(cdoc.count(w) == 1 for w in ("2 of 301", "(0.111", "0.095", "more than 1e-3 below in 56", "47 of 190",
                                        "up to 210 below", "within |0.95|", "within 6.6e-5", "in 412 series",
                                        "2.7e-5", ".unrefined", "up to 0.66", "in 37", "(shape 10, lambda 0)", "(up to 1.55",
                                        "(_STRONG_LAMBDA)")))
va = read("VALIDATION.md")
check("VALIDATION.md: the garch_fit row names test_v21213.py and the references in R (dt; sgt with p = 2, q = eta/2)",
      va.count("test_v21213.py (v2.12.13)") == 1 and "sgt::dsgt with p = 2 and q = eta/2" in va)

# SKILL.md and every file of econometrics/ but volatility.py, interpretation-rules.md and reporting.py (the version)
# equal v2.12.12's (a6ceba7; hashed from git there, LF)
CHANGED = {"econometrics/scripts/volatility.py", "econometrics/scripts/reporting.py",
           "econometrics/references/interpretation-rules.md"}
if reporting.SKILL_VERSION == "2.12.13":
    import subprocess  # noqa: E402
    try:
        ls = subprocess.run(["git", "ls-files", "econometrics"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        files = [f for f in ls.stdout.split("\n") if f] if ls.returncode == 0 and ls.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        files = None
    if files is None:
        files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and "results" not in p.parts]
    files = sorted(f for f in files if f not in CHANGED)
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).digest())
    check("every file of econometrics/ but volatility.py, interpretation-rules.md and reporting.py (174) equals v2.12.12's "
          "(SKILL.md included: no routing round)",
          len(files) == 174 and h.hexdigest() == "41534f9bd4f28a565db4108fa3a15e5c392e7d6620842bbd3df56f5142d49021",
          (len(files), h.hexdigest()))
    check("reporting.py differs from v2.12.12's only by the version line",
          hashlib.sha256((ROOT / "econometrics/scripts/reporting.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
          == "89993fcdc89ca1b60e45afc973051fa98f9fb090c4a15eac435af3602612ab4f")
else:
    print("SKIP the econometrics/ tree checks: they hold only while 2.12.13 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
