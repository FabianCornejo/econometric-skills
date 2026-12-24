"""
Regime detection: Markov-switching models (Hamilton, 1989), Gaussian hidden Markov
models and K-means clustering of market features, with the out-of-sample discipline
these methods usually lack.

Look-ahead traps handled here:
  * SMOOTHED probabilities P(s_t | all data) use the future. For real-time use
    (signals, backtests) use FILTERED probabilities P(s_t | data up to t).
  * Scalers, HMMs and K-means centroids must be fitted on the training window only.
  * Regime labels are arbitrary (state 0 in one fit can be state 1 in another);
    they are relabelled here by increasing volatility so 0 = calmest.

Functions
---------
markov_switching(y, k, ...)         statsmodels MarkovRegression/MarkovAutoregression + summary
regime_features(prices, ...)        returns, realized vol, drawdown, trend, range (no 'ta' needed)
kmeans_regimes(X, k, train_end)     K-means fitted on train, applied to all; validity indices
hmm_regimes(X, k, train_end)        Gaussian HMM (hmmlearn) with FILTERED state probabilities
forward_filter(loglik, pi0, P)      generic HMM forward recursion (filtered probabilities)
regime_summary(returns, labels)     frequency, mean, vol, Sharpe, average duration per regime
compare_labels(a, b)                adjusted Rand index + cross-tabulation
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import _quiet


def _relabel_by(values: pd.Series, labels: np.ndarray) -> tuple[np.ndarray, dict]:
    """Map arbitrary labels to 0..k-1 ordered by the mean of `values` within each label."""
    order = pd.Series(values.to_numpy()).groupby(labels).mean().sort_values().index.tolist()
    mapping = {old: new for new, old in enumerate(order)}
    return np.vectorize(mapping.get)(labels), mapping


# ---------------------------------------------------------------------------
# Markov switching (econometric workhorse)
# ---------------------------------------------------------------------------
def markov_switching(y: pd.Series, k_regimes: int = 2, order: int = 0, trend: str = "c",
                     switching_variance: bool = True, exog=None, search_reps: int = 20,
                     seed: int = 0, show: bool = True):
    """Markov-switching mean/variance (order=0) or autoregression (order>0).

    Returns dict with the fitted result, transition matrix, expected durations and
    filtered/smoothed probabilities (columns ordered from lowest to highest variance).

    statsmodels draws the `search_reps` random starting values from fresh OS entropy (0.15) or NumPy's global
    generator (0.14), so results changed from run to run, and an unlucky start can make the EM step fail ("SVD did not converge",
    seen on Windows CI; "Steady-state probabilities could not be constructed" too). The search now runs under `seed` (passed as `rng`, or as the global seed on 0.14, whose state is restored afterwards); if the
    fit still fails it is retried with other seeds and then without the random search, and the result
    records which attempt worked (`fit_attempt`).
    """
    import statsmodels.api as sm
    y = pd.Series(y).dropna().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if order == 0:
            mod = sm.tsa.MarkovRegression(y, k_regimes=k_regimes, trend=trend, exog=exog,
                                          switching_variance=switching_variance)
        else:
            mod = sm.tsa.MarkovAutoregression(y, k_regimes=k_regimes, order=order, trend=trend,
                                              switching_variance=switching_variance)
        attempts = [(seed + i, search_reps) for i in range(3)] + [(seed, 0)]
        res, errors, used = None, [], None
        import inspect
        takes_rng = "rng" in inspect.signature(mod.fit).parameters   # statsmodels >= 0.15; 0.14 uses np.random
        state = np.random.get_state()
        try:
            for sd, reps in attempts:
                np.random.seed(sd)
                kw = {"rng": np.random.default_rng(sd)} if takes_rng else {}
                try:
                    cand = mod.fit(search_reps=reps, disp=False, **kw)
                except (np.linalg.LinAlgError, ValueError, RuntimeError) as e:   # EM/SVD or steady-state failures
                    errors.append(f"seed {sd}, search_reps {reps}: {e}")
                    continue
                if np.all(np.isfinite(np.asarray(cand.params))) and np.isfinite(cand.llf):
                    res, used = cand, {"seed": sd, "search_reps": reps}
                    break
                errors.append(f"seed {sd}, search_reps {reps}: non-finite estimates")
        finally:
            np.random.set_state(state)
        if res is None:
            raise RuntimeError("Markov-switching fit failed for every starting strategy: " + "; ".join(errors))
    names = list(res.model.param_names)
    prm = np.asarray(res.params)
    sig = [prm[names.index(f"sigma2[{i}]")] if f"sigma2[{i}]" in names else prm[names.index("sigma2")]
           for i in range(k_regimes)]
    order_idx = np.argsort(sig)
    P = res.regime_transition[:, :, 0]               # P[i, j] = P(s_t = i | s_{t-1} = j)
    P = P[np.ix_(order_idx, order_idx)].T            # rows = from, cols = to
    durations = 1 / (1 - np.diag(P))
    filt = res.filtered_marginal_probabilities
    smth = res.smoothed_marginal_probabilities
    filt = pd.DataFrame(np.asarray(filt)[:, order_idx], index=y.index[-len(filt):])
    smth = pd.DataFrame(np.asarray(smth)[:, order_idx], index=y.index[-len(smth):])
    regimes = []
    for new, old in enumerate(order_idx):
        c = prm[names.index(f"const[{old}]")] if f"const[{old}]" in names else np.nan
        regimes.append({"regime": new, "mean": c, "variance": sig[old], "sd": np.sqrt(sig[old]),
                        "expected_duration": durations[new], "share_time_smoothed": smth[new].mean()})
    summary = pd.DataFrame(regimes).set_index("regime")
    if show:
        print(f"\nMarkov switching, {k_regimes} regimes (0 = lowest variance) | loglik {res.llf:.1f}, AIC {res.aic:.1f}")
        print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
        print("Transition matrix (row = from, col = to):")
        print(pd.DataFrame(P).to_string(float_format=lambda v: f"{v:.3f}"))
        print("Use filtered probabilities for anything real-time; smoothed ones look into the future.")
    return {"result": res, "summary": summary, "transition": pd.DataFrame(P),
            "filtered": filt, "smoothed": smth, "fit_attempt": used}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def regime_features(prices: pd.Series, vol_window: int = 20, trend_window: int = 50,
                    high: pd.Series | None = None, low: pd.Series | None = None) -> pd.DataFrame:
    """Backward-looking features (each row uses data up to that date only).

    Columns: ret_1 (log return), ret_20 (20-day log return), vol_20 (SD of log returns over vol_window days x
    sqrt(252); the name stays vol_20 whatever vol_window is), vol_ratio (SD over 5 days / SD over 60 days), drawdown
    (price over its running maximum - 1), trend (price over its trend_window-day mean - 1) and, with high and low,
    range ((high - low)/price). ret_20 and vol_ratio use fixed windows that do not follow vol_window. Rows with a
    window not yet full are dropped, so the first row is the max(61, vol_window + 1, trend_window)-th price (the
    61st with the defaults); rows with NaN or +-inf anywhere (a zero or missing price; 60 days without a price change,
    where vol_ratio is 0/0) are dropped too, without a warning (v2.12.10): a zero or missing price removes every row
    whose windows contain it (61 rows with the defaults). vol_window must be at least 2 and trend_window at least 1:
    other values are refused (v2.12.15; before, vol_window 1 or 0 and trend_window 0 gave an empty table without a
    word). A series shorter than the windows still gives an empty table."""
    for nm, w, least in (("vol_window", vol_window, 2), ("trend_window", trend_window, 1)):
        if isinstance(w, (bool, np.bool_)) or not isinstance(w, (int, np.integer)) or w < least:
            raise ValueError(f"{nm} must be an integer of at least {least} (the number of days in the window); got {w!r}")
    p = prices.astype(float)
    r = np.log(p).diff()
    f = pd.DataFrame(index=p.index)
    f["ret_1"] = r
    f["ret_20"] = np.log(p / p.shift(20))
    f["vol_20"] = r.rolling(vol_window).std() * np.sqrt(252)
    f["vol_ratio"] = r.rolling(5).std() / r.rolling(60).std()
    f["drawdown"] = p / p.cummax() - 1
    f["trend"] = p / p.rolling(trend_window).mean() - 1
    if high is not None and low is not None:
        f["range"] = (high - low) / p
    return f.replace([np.inf, -np.inf], np.nan).dropna()


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
# v2.12.15: measured with this function on data without groups (claude/scripts/v21215/mede_silhouette.py in the
# development repository: 40 seeds per cell, means)
SILHOUETTE_NOTE = ("The silhouette has no cut-off for strong structure: K-means on data WITHOUT groups gives about "
                   "this much. Independent normal features (n 200 to 2000, k 2 to 4) average 0.53 to 0.56 with "
                   "one feature, 0.31 to 0.35 with two, 0.22 to 0.25 with three, 0.13 to 0.15 with five and 0.07 to "
                   "0.09 with ten (fat tails: 0.02 to 0.06 less). Correlated or skewed features give much more "
                   "without any group (the six regime_features of a random walk: 0.16 to 0.28; five features "
                   "correlated at 0.9: 0.41; five lognormal ones: 0.41). A value above these references is not "
                   "evidence of regimes: compare k with choose_k and check the regimes out of sample.")


def kmeans_regimes(X: pd.DataFrame, k: int = 3, train_end=None, order_by: str | None = None,
                   seed: int = 42, show: bool = True) -> dict:
    """Fit scaler + K-means on X.loc[:train_end], assign every row. Labels are ordered
    by the training mean of `order_by` (default: first column containing 'vol').

    The silhouette has no cut-off for "strong structure" (v2.12.15: the line printed said > 0.5 strong, < 0.25
    weak): K-means cuts data without any group into k pieces too, and the silhouette of those pieces depends on the
    number of features, their correlation and their shape (SILHOUETTE_NOTE, printed with the result, has the values
    measured: a reference for independent normal features, and three cases far above it). No value of the silhouette shows
    regimes by itself: compare across k (choose_k) and check that the regimes mean something out of sample."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    from sklearn.preprocessing import StandardScaler
    X = X.dropna()
    tr = X.loc[:train_end] if train_end is not None else X
    sc = StandardScaler().fit(tr)
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(sc.transform(tr))
    lab_all = km.predict(sc.transform(X))
    key = order_by or next((c for c in X.columns if "vol" in c), X.columns[0])
    _, mapping = _relabel_by(tr[key], km.labels_)
    labels = pd.Series(np.vectorize(mapping.get)(lab_all), index=X.index, name="kmeans_regime")
    Ztr = sc.transform(tr)
    scores = {"silhouette": silhouette_score(Ztr, km.labels_, sample_size=min(5000, len(Ztr)), random_state=seed),
              "davies_bouldin": davies_bouldin_score(Ztr, km.labels_),
              "calinski_harabasz": calinski_harabasz_score(Ztr, km.labels_)}
    if show:
        print(f"\nK-means (k={k}) fitted on {len(tr)} training rows, ordered by {key}: "
              f"silhouette {scores['silhouette']:.3f}, Davies-Bouldin {scores['davies_bouldin']:.2f} (lower is better)")
        print("  " + SILHOUETTE_NOTE)
    return {"labels": labels, "scores": scores, "model": km, "scaler": sc}


def choose_k(X: pd.DataFrame, ks=range(2, 7), train_end=None, seed: int = 42) -> pd.DataFrame:
    rows = []
    for k in ks:
        r = kmeans_regimes(X, k, train_end, seed=seed, show=False)
        rows.append({"k": k, **r["scores"], "inertia": r["model"].inertia_})
    return pd.DataFrame(rows).set_index("k")


# ---------------------------------------------------------------------------
# Hidden Markov model
# ---------------------------------------------------------------------------
P_ROW_TOL = 1e-5    # v2.12.15: rows of a transition matrix may miss 1 by this much: float32, or 6 printed decimals with
                    # up to 20 states (a row of k entries rounded to 6 decimals misses 1 by up to k/2 x 1e-6)


def forward_filter(loglik: np.ndarray, pi0: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Filtered probabilities P(s_t | x_1..x_t). loglik[t, j] = log p(x_t | s_t = j);
    P[i, j] = P(s_t = j | s_{t-1} = i). pi0 is the distribution of the state at the first observation: weights
    that are not negative with a positive sum (they are normalised).

    v2.12.15: inputs that are not probabilities are refused with a ValueError (before, a negative entry of pi0 gave
    "probabilities" such as 5 and -4, a pi0 of zeros gave NaN, and rows of P that do not add to 1 went through), and
    so is an observation that has likelihood zero under every state that can be reached (before: a row of NaN). The
    rows of P may miss 1 by up to 1e-5 (a matrix in float32, or typed from a table with 6 decimals and up to 20
    states); the filter normalises at every step."""
    loglik = np.asarray(loglik, float)
    pi0 = np.asarray(pi0, float).ravel()
    P = np.asarray(P, float)
    if loglik.ndim != 2:
        raise ValueError("loglik must be a T x k array of log densities, one column per state")
    T, k = loglik.shape
    if pi0.shape != (k,) or P.shape != (k, k):
        raise ValueError(f"with {k} states (columns of loglik), pi0 must have {k} entries and P must be {k} x {k}; "
                         f"got {pi0.shape} and {P.shape}")
    if not np.all(np.isfinite(pi0)) or np.any(pi0 < 0) or not pi0.sum() > 0:
        raise ValueError("pi0 must be weights that are not negative, with a positive sum (the distribution of the "
                         "state at the first observation)")
    what = "P must be a transition matrix (P[i, j] = P(s_t = j | s_{t-1} = i))"
    if not np.all(np.isfinite(P)):
        raise ValueError(f"{what}: it has an entry that is NaN or infinite")
    if np.any(P < 0):
        raise ValueError(f"{what}: it has a negative entry ({float(P.min()):.3g})")
    gap = float(np.max(np.abs(P.sum(axis=1) - 1)))
    if gap > P_ROW_TOL:
        raise ValueError(f"{what}: every row must add to 1, and the largest |row sum - 1| here is {gap:.3g} (up to "
                         f"{P_ROW_TOL:g} is accepted)")
    if np.any(np.isnan(loglik)) or np.any(loglik == np.inf):
        raise ValueError("loglik has NaN or +inf: every entry must be a log density (-inf for an impossible value)")
    alpha = np.zeros((T, k))
    prior = pi0 / pi0.sum()
    for t in range(T):
        m = loglik[t].max()
        a = prior * np.exp(loglik[t] - m) if np.isfinite(m) else np.zeros(k)
        if not a.sum() > 0:
            raise ValueError(f"observation {t} (counting from 0) has likelihood zero under every state that can be "
                             "reached: the model cannot have produced it (check the densities and the zeros of pi0 "
                             "and P)")
        alpha[t] = a / a.sum()
        prior = alpha[t] @ P
    return alpha


def hmm_regimes(X: pd.DataFrame, n_states: int = 3, train_end=None, covariance_type: str = "diag",
                order_by: str | None = None, seed: int = 42, show: bool = True) -> dict:
    """Gaussian HMM (hmmlearn) fitted on the training window. Returns FILTERED state
    probabilities for every row (real-time usable) and the Viterbi path on the training
    window (in-sample description only)."""
    from setup_env import require_extra   # optional extra 'regimes' (v2.5.0.1: no separate pip command)
    require_extra("regimes", "hmm_regimes (or markov_switching, which only needs statsmodels)", only=("hmmlearn",))
    from hmmlearn.hmm import GaussianHMM
    from scipy.stats import multivariate_normal
    from sklearn.preprocessing import StandardScaler
    X = X.dropna()
    tr = X.loc[:train_end] if train_end is not None else X
    sc = StandardScaler().fit(tr)
    Ztr, Z = sc.transform(tr), sc.transform(X)
    best = None
    for s in range(5):                                  # EM is local: several starts
        m = GaussianHMM(n_components=n_states, covariance_type=covariance_type, n_iter=500,
                        random_state=seed + s).fit(Ztr)
        sc_ = m.score(Ztr)
        if best is None or sc_ > best[1]:
            best = (m, sc_)
    m = best[0]
    covs = m.covars_
    ll = np.column_stack([multivariate_normal(m.means_[j], covs[j], allow_singular=True).logpdf(Z)
                          for j in range(n_states)])
    filt = forward_filter(ll, m.startprob_, m.transmat_)
    key = order_by or next((c for c in X.columns if "vol" in c), X.columns[0])
    _, mapping = _relabel_by(tr[key], m.predict(Ztr))
    inv = np.argsort([mapping.get(j, j) for j in range(n_states)])
    filt = pd.DataFrame(filt[:, inv], index=X.index)
    labels = filt.idxmax(axis=1).rename("hmm_regime")
    P = pd.DataFrame(m.transmat_[np.ix_(inv, inv)])
    if show:
        print(f"\nGaussian HMM ({n_states} states) on {len(tr)} training rows | loglik {best[1]:.1f}")
        print("Transition matrix (row = from, col = to), states ordered by", key)
        print(P.to_string(float_format=lambda v: f"{v:.3f}"))
        print("Expected durations:", np.round(1 / (1 - np.diag(P.to_numpy())), 1))
    return {"labels": labels, "filtered": filt, "transition": P, "model": m, "scaler": sc}


# ---------------------------------------------------------------------------
# Reading the regimes
# ---------------------------------------------------------------------------
FLAT_VOL = 1e-8     # v2.12.15: SD at or below this share of |mean| per period is no variation (measured: mede_cortes.py)
NEAR_FLAT_VOL = 0.1   # SD at or below this share of |mean| (a Sharpe above 10 per period) is flagged (mede_r1.py)
NEAR_FLAT_MIN = 5     # ... in a regime of at least this many rows (with 2 or 3 rows chance alone gives it)


def _aligned(a, b, na: str, nb: str, what: str) -> pd.DataFrame:
    """Two series of the same rows in one frame, rows with a missing value dropped. Series are matched on the index;
    arrays and lists (v2.12.15) by position, and must have the same length."""
    sa, sb = isinstance(a, pd.Series), isinstance(b, pd.Series)
    if not sa:
        a = pd.Series(np.asarray(a).ravel(), index=b.index if sb and len(b) == np.size(a) else None)
    if not sb:
        b = pd.Series(np.asarray(b).ravel(), index=a.index if len(a) == np.size(b) else None)
    if not (sa and sb) and len(a) != len(b):
        raise ValueError(f"{what}: the two inputs have {len(a)} and {len(b)} values; without an index on both they "
                         "are matched by position and must have the same length")
    if not (a.index.is_unique and b.index.is_unique) and not a.index.equals(b.index):
        raise ValueError(f"{what}: an index has repeated labels and the two indexes differ, so the rows cannot be "
                         "matched; give both the same index, or drop the repeated labels")
    d = pd.concat([a.rename(na), b.rename(nb)], axis=1).dropna()
    if len(d) == 0:
        raise ValueError(f"{what}: no row in common once missing values are dropped (the two series are matched on "
                         "their index: do they share it?)")
    return d


def regime_summary(returns: pd.Series, labels: pd.Series, periods: int = 252, show: bool = True) -> pd.DataFrame:
    """What each regime looks like: time in it, annualized mean and volatility of the returns, Sharpe, mean run length.

    Returns a DataFrame (v2.12.15: columns exact), one row per regime label (index named "s"), columns
      "share_time"    share of the rows in the regime
      "ann_mean"      mean return x periods
      "ann_vol"       SD of the returns (ddof 1) x sqrt(periods); NaN for a regime of one row
      "sharpe"        ann_mean / ann_vol, the risk-free rate taken as 0 (pass excess returns for the usual Sharpe);
                      NaN for a regime of one row or without variation; kept, with a notice, when the SD is a
                      tenth of |mean| or less
      "avg_duration"  mean length of the runs of the label, in rows
    attrs["warnings"]  list of dicts with keys ["level", "message", "action"], printed when there is one and show is
                       True
    Example (t = the result): t.loc[0, "sharpe"]; t.attrs["warnings"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    returns and labels are matched on their index (arrays and lists: by position) and rows with a missing value are
    dropped. periods is the number of rows in a year (252 daily, 12 monthly) and must be positive.

    v2.12.15: a regime whose returns do not vary has no Sharpe ratio. Before, a constant return gave an infinite
    Sharpe, and a constant RATE with the returns taken from prices (np.log(p).diff(), pct_change) gave a finite one
    above 1e4 in 99% of 6,000 cases, because the SD was rounding. Two rules.
    NaN with a warning: SD of 1e-8 of |mean| or less per period. This catches a constant return, and a constant rate
    only when the prices carry full double precision (measured on prices from 0.01 to 1e9 growing at 1e-6 to 0.1 per
    period: rounding leaves at most 1.8e-9). It does NOT reliably catch prices published with 8 decimals or fewer
    (NaN in 21% of the regimes with 8 decimals, in none with 6 or fewer), prices in float32, or rates below 1e-7 per
    period: their rounding usually leaves more than 1e-8.
    A notice, numbers kept: SD of a tenth of |mean| or less (a Sharpe above 10 in size per period, 159 a year with
    daily data) in a regime of 5 rows or more. Measured on a fixed rate of 0.8% to 17% a year with daily rows: it
    flags every regime from prices with 6 or 8 decimals or in float32 that the first rule left, 94% to 95% with 4
    decimals and 45% to 50% with 2 decimals (cents: the rest print a Sharpe with a median of 10 to 13, and up to 159,
    without any flag). Daily returns with a true annual Sharpe of 0.5 to 20 were flagged in 0.1% of regimes of 5 rows
    at most, and in none of 10 rows or more. The cut is per row, so with monthly rows it is nearer: an annual Sharpe
    of 10 is flagged in 1.5% of regimes of 5 rows, one of 20 in 15%. Returns that really have almost no risk (a money-
    market rate) get the notice often, as intended, and so do labels cut from the returns themselves (20 quantile bins
    of the return)."""
    if (isinstance(periods, (bool, np.bool_)) or not isinstance(periods, (int, float, np.integer, np.floating))
            or not (np.isfinite(periods) and periods > 0)):
        raise ValueError(f"periods must be a positive number, the rows in a year (252 daily, 12 monthly); got {periods!r}")
    d = _aligned(returns, labels, "r", "s", "regime_summary")
    d["r"] = d["r"].astype(float)
    runs = (d["s"] != d["s"].shift()).cumsum()
    dur = d.groupby(runs)["s"].agg(["first", "size"]).groupby("first")["size"].mean()
    g = d.groupby("s")["r"]
    size, mean, sd = g.size(), g.mean(), g.std()
    out = pd.DataFrame({"share_time": size / len(d), "ann_mean": mean * periods, "ann_vol": sd * np.sqrt(periods)})
    flat = (size >= 2) & (sd <= FLAT_VOL * mean.abs())
    with np.errstate(divide="ignore", invalid="ignore"):
        out["sharpe"] = (out["ann_mean"] / out["ann_vol"]).where(~flat, np.nan)
    out["avg_duration"] = dur
    from reporting import _finding, _print_findings
    warns = []
    if flat.any():
        warns.append(_finding(
            "warning", f"regime(s) {', '.join(str(i) for i in out.index[flat.to_numpy()])}: the returns do not vary (SD "
            "of 1e-8 of |mean| or less: a constant return, or a constant rate up to the rounding of the prices), so "
            "the Sharpe ratio is not defined and is NaN",
            "do not report a Sharpe ratio for it; say that the regime has no variation in the returns and check why "
            "(a fixed-rate period, stale or filled-in prices, labels that isolate a few equal days)"))
    with np.errstate(invalid="ignore"):
        near = (size >= NEAR_FLAT_MIN) & ~flat & (sd <= NEAR_FLAT_VOL * mean.abs())
    if near.any():
        warns.append(_finding(
            "notice", f"regime(s) {', '.join(str(i) for i in out.index[near.to_numpy()])}: the returns barely vary (SD "
            "of a tenth of |mean| or less, a Sharpe ratio above 10 in size per period), which returns with risk "
            "rarely show; the numbers are kept",
            "check the regime before quoting its Sharpe ratio: a fixed-rate period, prices that are stale, filled "
            "in or rounded, or labels made from the returns themselves give it. If the returns are a rate without "
            "risk, say so and do not rank regimes by it"))
    one = size == 1
    if one.any():
        warns.append(_finding(
            "notice", f"regime(s) {', '.join(str(i) for i in out.index[one.to_numpy()])}: one row only, so the "
            "volatility and the Sharpe ratio are NaN",
            "report its share of time only; a regime of one row is usually an outlier given a label of its own"))
    out.attrs["warnings"] = warns
    if show and warns:
        _print_findings(warns)
    return _quiet.tell(out, show, "regimes.regime_summary")


def compare_labels(a: pd.Series, b: pd.Series) -> dict:
    """Agreement of two labelings of the same rows: {"ARI": adjusted Rand index, "crosstab": the cross table}.
    The series are matched on their index (arrays and lists: by position); rows with a missing label are dropped.
    v2.12.15: fewer than two rows in common is refused (before, series without a common index gave ARI = 1.0 on
    zero pairs), and so are indexes with repeated labels that differ (before: a pandas reindexing error)."""
    from sklearn.metrics import adjusted_rand_score
    d = _aligned(a, b, "a", "b", "compare_labels")
    if len(d) < 2:
        raise ValueError("compare_labels: one row in common; the adjusted Rand index compares pairs of rows and "
                         "needs at least two")
    return {"ARI": adjusted_rand_score(d["a"], d["b"]), "crosstab": pd.crosstab(d["a"], d["b"])}
