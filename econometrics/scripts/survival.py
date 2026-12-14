"""
Duration (survival / time-to-event) analysis with statsmodels: how long until a case
is decided, a civil servant leaves, a loan defaults, a customer churns, a patient dies.

Why not OLS on durations: spells still in progress at the end of the data are
right-censored (we only know duration > observed time). Dropping them or treating
the censoring time as the event time biases everything downward.

Functions
---------
kaplan_meier(df, duration, event, group)     survival curves, median survival, survival at chosen times
logrank(df, duration, event, group)          H0: identical survival curves across groups
cox(df, formula, duration, event, ...)       Cox PH: hazard ratios with CIs, robust/clustered SE, strata
ph_test(result, df, duration)                proportional-hazards check via scaled Schoenfeld residuals vs time
person_period(df, id, duration, event, ...)  expand to discrete-time format (logit/cloglog hazard models)

Requires statsmodels; `lifelines` (optional) adds parametric AFT models and plots.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def kaplan_meier(df: pd.DataFrame, duration: str, event: str, group: str | None = None,
                 times: list[float] | None = None, show: bool = True) -> dict:
    """Kaplan-Meier survival curves (statsmodels SurvfuncRight), overall or by group.

    Returns a dict (v2.7.3: keys exact):
      "summary"        DataFrame, index named "group" (the group's values, or "all" without group), columns
                       ["n", "events", "censored_share", "median_survival", "median_ci_low", "median_ci_high"],
                       then one column "S(<t>)" per value in times, labelled as given ("S(12)", "S(12.0)"); the median
                       is NaN when the curve does not reach 0.5, and each CI limit can be NaN or inf on its own;
                       rows with a missing group are left out
      "curves"         dict keyed like the summary's index, each a DataFrame indexed by "Time" with columns
                       ["Surv prob", "Surv prob SE", "num at risk", "num events"]
    Example (r = the result): r["summary"]["median_survival"]; r["curves"][r["summary"].index[0]]["Surv prob"]
    """
    import statsmodels.api as sm
    groups = [(None, df)] if group is None else list(df.groupby(group))
    curves, summ = {}, []
    for g, sub in groups:
        sf = sm.SurvfuncRight(sub[duration].astype(float), sub[event].astype(int))
        tab = sf.summary()
        curves[g if g is not None else "all"] = tab
        row = {"group": g if g is not None else "all", "n": len(sub), "events": int(sub[event].sum()),
               "censored_share": 1 - sub[event].mean()}
        try:
            row["median_survival"] = sf.quantile(0.5)
            lo, hi = sf.quantile_ci(0.5)
            row["median_ci_low"], row["median_ci_high"] = lo, hi
        except Exception:
            row["median_survival"] = np.nan
        for t in times or []:
            s = tab.loc[tab.index <= t, "Surv prob"]
            row[f"S({t})"] = float(s.iloc[-1]) if len(s) else 1.0
        summ.append(row)
    summary = pd.DataFrame(summ).set_index("group")
    if show:
        print("\nKaplan-Meier")
        print(summary.to_string(float_format=lambda v: f"{v:.3f}"))
        if (summary["censored_share"] > 0.5).any():
            print("  More than half the spells are censored: the median may be undefined or imprecise.")
    return {"summary": summary, "curves": curves}


def logrank(df: pd.DataFrame, duration: str, event: str, group: str, strata: str | None = None) -> dict:
    """Log-rank test (statsmodels survdiff) of H0: the same survival curve in every group (within strata if given).

    Returns a dict (v2.7.3: keys exact):
      "chi2"           float
      "df"             int, number of groups − 1
      "p"              float
      "conclusion"     str, read at 5%
    Example (r = the result): r["p"]

    A missing value in duration, event, group or strata raises ValueError (v2.7.4; before, a missing group gave a
    TypeError from statsmodels, a missing numeric one a LinAlgError): drop those rows or give the group a label.
    """
    from statsmodels.duration.survfunc import survdiff
    cols = [duration, event, group] + ([strata] if strata is not None else [])
    miss = df[cols].isna()
    if miss.any().any():
        where = ", ".join(f"{c!r}: {int(miss[c].sum())}" for c in cols if miss[c].any())
        raise ValueError(f"logrank: missing values ({where} rows): drop those rows or give the group a label; a "
                         "missing group is not a group of its own")
    chi2, p = survdiff(df[duration].astype(float), df[event].astype(int), df[group],
                       strata=None if strata is None else df[strata])
    return {"chi2": chi2, "df": df[group].nunique() - 1, "p": p,
            "conclusion": "survival differs across groups" if p < 0.05 else "no significant difference"}


def _cox_score_residuals(time: np.ndarray, status: np.ndarray, X: np.ndarray, beta: np.ndarray,
                         strata: np.ndarray | None = None, ties: str = "efron") -> np.ndarray:
    """Score residuals of the Cox partial likelihood (Therneau & Grambsch 2000, sec. 3.7), by stratum, with Efron or
    Breslow handling of tied event times. For an event time u with d tied events, risk-set sums S0_j, S1_j for
    j = 0..d-1 remove the fraction j/d of the tied events (Efron; j/d = 0 for Breslow). A tied event's own term is
    x_i minus the mean of the d weighted means; the compensator gives full weight to the rest of the risk set and
    weight 1 - j/d to the tied events. A row censored before the first event of its stratum gets 0 (no event time
    at or before it). The residuals add up to the score of the same likelihood (0 at its maximum).
    (statsmodels' PHReg.score_residuals uses Breslow increments with any ties setting and returns NaN for rows
    censored before the first event; v2.6.7 computes them here.) Times are tied when exactly equal (R's coxph
    also merges times that differ only by floating-point error, timefix = TRUE). With a linear predictor that
    spans more than about 700 within a stratum (a degenerate fit) the risk-set sums underflow."""
    n, p = X.shape
    out = np.zeros((n, p))
    strata = np.zeros(n) if strata is None else np.asarray(strata)
    efron = ties == "efron"
    for s in pd.unique(strata):
        ix = np.flatnonzero(strata == s)
        t, e, x = time[ix], status[ix].astype(bool), X[ix]
        x = x - x.mean(axis=0)                             # residuals do not depend on a shift of x; centring
                                                           # keeps exp(eta) and the sums well scaled
        u_times = np.unique(t[e])
        if len(u_times) == 0:
            continue
        eta = x @ beta
        w = np.exp(eta - eta.max())                        # the scale cancels in every ratio below
        o = np.argsort(t, kind="mergesort")
        ts = t[o]
        cw = np.cumsum(w[o][::-1])[::-1]                   # sum of w over t >= ts[k]
        cwx = np.cumsum((w[o, None] * x[o])[::-1], axis=0)[::-1]
        K = len(u_times)
        a_r, a_d = np.zeros(K), np.zeros(K)
        b_r, b_d, xbar_ev = np.zeros((K, p)), np.zeros((K, p)), np.zeros((K, p))
        lo = np.searchsorted(ts, u_times, side="left")
        hi = np.searchsorted(ts, u_times, side="right")
        for k, u in enumerate(u_times):
            j0 = lo[k]
            blk = o[lo[k]:hi[k]]                           # rows with time u (sorted order)
            tied = blk[e[blk]]                             # the events among them
            dd = len(tied)
            s0_d, s1_d = w[tied].sum(), (w[tied, None] * x[tied]).sum(axis=0)
            f = np.arange(dd) / dd if efron else np.zeros(dd)
            s0 = cw[j0] - f * s0_d
            xb = (cwx[j0][None, :] - f[:, None] * s1_d[None, :]) / s0[:, None]
            a_r[k], b_r[k] = (1 / s0).sum(), (xb / s0[:, None]).sum(axis=0)
            a_d[k], b_d[k] = ((1 - f) / s0).sum(), ((1 - f)[:, None] * xb / s0[:, None]).sum(axis=0)
            xbar_ev[k] = xb.mean(axis=0)
        ca, cb = np.cumsum(a_r), np.cumsum(b_r, axis=0)
        kk = np.searchsorted(u_times, t, side="right")    # number of event times <= t_i
        has = kk > 0
        A = np.where(has, ca[np.maximum(kk - 1, 0)], 0.0)
        B = np.where(has[:, None], cb[np.maximum(kk - 1, 0)], 0.0)
        ke = kk[e] - 1                                     # an event's own time
        A[e] += a_d[ke] - a_r[ke]
        B[e] += b_d[ke] - b_r[ke]
        r = -(w[:, None] * (x * A[:, None] - B))
        r[e] += x[e] - xbar_ev[ke]
        out[ix] = r
    return out


def _cox_sandwich(mod, res, groups, ties: str):
    """Lin-Wei sandwich I^-1 (sum over groups of s_g s_g') I^-1 from _cox_score_residuals. Clusters are coded with
    pd.factorize (labels of any type); a missing cluster label is an error, not a cluster of its own."""
    from statsmodels.duration.hazard_regression import PHRegResults
    codes, _ = pd.factorize(pd.Series(np.asarray(groups, dtype=object)), sort=False)
    if (codes < 0).any():
        raise ValueError(f"cluster has {(codes < 0).sum()} missing label(s): drop those rows or fill the cluster id")
    params = np.asarray(res.params)
    strata = np.asarray(mod.strata) if getattr(mod, "strata", None) is not None else None
    sr = _cox_score_residuals(np.asarray(mod.endog, float), np.asarray(mod.status), np.asarray(mod.exog, float),
                              params, strata, ties)
    sg = np.zeros((codes.max() + 1, sr.shape[1]))
    np.add.at(sg, codes, sr)
    h_inv = np.linalg.inv(mod.hessian(params))
    cov = h_inv @ (sg.T @ sg) @ h_inv
    return PHRegResults(mod, params, cov, covariance_type="robust")


def cox(df: pd.DataFrame, formula: str, duration: str, event: str, ties: str = "efron",
        strata: str | None = None, cluster: str | None = None, robust: bool = True, show: bool = True):
    """Cox proportional hazards. formula = right-hand side only, e.g. "age + C(sex) + C(region)".

    Returns a tuple (v2.7.3): unpack it, res, tab = cox(...) (one name gets the tuple):
      res              statsmodels PHRegResults (.params, .bse, .model, .schoenfeld_residuals); res.hr_table is tab
      tab              DataFrame, index = the design's covariate names ("x", "C(sex)[T.m]"), columns
                       ["coef", "HR", "HR_ci_low", "HR_ci_high", "se", "p"]; coef and se on the log-hazard scale,
                       HR = exp(coef) with a 95% CI; se robust (default), clustered (cluster=) or model-based
                       (robust=False)
      tab.attrs["dropped_rows"]  int (v2.7.4), rows left out for a missing duration, event, stratum or covariate
      tab.attrs["se_type"], res.se_type  str (v2.12.12), "model-based", "robust (Lin-Wei sandwich)" or
                       "cluster-robust by <cluster> (Lin-Wei sandwich)"; reporting.regression_table prints it
    Example (r = the result): r[1]["HR"]; r[1].loc[r[1].index[0], "p"]; r[0].params

    No intercept is estimated (the baseline hazard absorbs it), so do not add '0 +'.
    cluster: groups for a sandwich (Lin-Wei) variance; robust=True uses each row as its
    own group when no cluster is given. Returns (result, hazard-ratio table).

    The sandwich is computed here from score residuals of the same likelihood (v2.6.7, _cox_score_residuals):
    statsmodels' own robust covariance was NaN whenever a row is censored before the first event of its stratum
    (about a quarter of samples with early censoring) and, with tied event times and ties="efron", too small
    (it uses Breslow increments). Checked against R survival::coxph(robust = TRUE) with ties, strata and clusters
    (tools/r_reference/cox_v267_reference.R). A missing cluster label raises an error.
    v2.7.4: rows with a missing covariate or stratum (dropped by the formula) are left out of the robust and clustered
    variance too (before, the groups kept those rows and the fit failed with "array is not broadcastable"); a
    sample with no event raises ValueError (before, an IndexError)."""
    import statsmodels.formula.api as smf
    # v2.7.4 (review r1 B2): rows are tracked by position, so a repeated index label does not multiply them
    d0 = df.reset_index(drop=True)
    d = d0.dropna(subset=[duration, event]).copy()
    kw = {"status": d[event].astype(int), "ties": ties}
    if strata:
        kw["strata"] = d[strata]
    try:
        mod = smf.phreg(f"{duration} ~ {formula}", d, **kw)
    except ValueError as e:
        if "zero-size" in str(e):                      # review r1 N3: every row dropped for a missing value
            raise ValueError("cox: no row is left after dropping rows with a missing duration, event, stratum or "
                             "covariate") from e
        raise
    pos = np.asarray(mod.data.row_labels)              # positions in df of the rows the formula kept
    used = d0.iloc[pos]
    if not (used[event].astype(int) == 1).any():
        raise ValueError(f"cox: no event in the {len(used)} rows used ({event!r} is never 1): the hazard ratios are "
                         "not identified")
    fit_kw = {}
    if cluster is not None:
        fit_kw["groups"] = used[cluster]
    elif robust:
        fit_kw["groups"] = np.arange(len(used))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # statsmodels' own robust covariance (fit(groups=...)) is NaN or wrong in the cases above and roughly
        # quadratic in n; the skill builds the sandwich itself, so the model is fitted without groups
        res = mod.fit()
        if "groups" in fit_kw:
            res = _cox_sandwich(mod, res, np.asarray(fit_kw["groups"]), ties)
    names = mod.exog_names
    b = np.asarray(res.params)
    se = np.asarray(res.bse)
    z = stats.norm.ppf(0.975)
    tab = pd.DataFrame({"coef": b, "HR": np.exp(b), "HR_ci_low": np.exp(b - z * se),
                        "HR_ci_high": np.exp(b + z * se), "se": se,
                        "p": 2 * (1 - stats.norm.cdf(np.abs(b / se)))}, index=names)
    dropped = int(len(df) - len(used))
    tab.attrs["dropped_rows"] = dropped
    if show:
        print(f"\nCox PH ({ties} ties; SE {'clustered by ' + cluster if cluster else 'robust' if robust else 'model-based'}"
              + (f"; stratified by {strata}" if strata else "") + f"); N = {len(used)}, "
              f"events = {int((used[event].astype(int) == 1).sum())}")
        if dropped:
            print(f"  {dropped} row(s) left out for a missing duration, event, stratum or covariate.")
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
        print("  HR > 1: higher hazard (event happens sooner); HR < 1: lower hazard (longer duration).")
        print("  A HR of 1.25 means a 25% higher instantaneous event rate, not a 25% shorter duration.")
    # v2.12.12: the type of standard error, for reporting.regression_table (res or tab)
    se_type = (f"cluster-robust by {cluster} (Lin-Wei sandwich)" if cluster is not None
               else "robust (Lin-Wei sandwich)" if robust else "model-based")
    tab.attrs["se_type"] = se_type
    res.se_type = se_type
    res.hr_table = tab
    res.rows_used = pos                                # v2.7.4: positions in df of the rows used (ph_test reads them)
    return res, tab


def ph_test(res, df: pd.DataFrame, duration: str, event: str, transform: str = "rank",
            show: bool = True) -> pd.DataFrame:
    """Proportional-hazards check in the spirit of Grambsch & Therneau (1994).

    Returns a DataFrame (v2.7.3: columns exact), one row per covariate of res:
      columns ["rho", "p", "PH_violated_5%"]; index named "covariate" (the names of cox's tab); "PH_violated_5%" is
              True when p < 0.05
    res is the first element of cox()'s tuple, and df, duration, event the ones given to cox. show=False
    (v2.7.3) returns the table without printing it (before, it always printed).
    Example (r = the result): r.loc[r.index[0], "p"]; r["PH_violated_5%"].any()

    Correlates each covariate's Schoenfeld residuals (at event times) with a function
    of time. A significant correlation means the hazard ratio changes over time.
    Remedies: stratify on that variable, interact it with time, or split the period.
    v2.7.4: uses the rows the Cox fit used (a row with a missing covariate is left out, as in cox); before, it
    dropped only rows with a missing duration or event and failed with "operands could not be broadcast". df must be
    the one given to cox (same rows, same order); another df raises ValueError instead of using the wrong rows."""
    pos = getattr(res, "rows_used", None)               # set by cox (positions in its df)
    if pos is not None:
        # review r2 B1: positions only mean something in the df given to cox; check the rows before using them
        same = len(pos) == 0 or int(np.max(pos)) < len(df)
        if same:
            d = df.iloc[pos]
            same = (np.array_equal(d[duration].astype(float).to_numpy(), np.asarray(res.model.endog, float))
                    and np.array_equal(d[event].astype(int).to_numpy(), np.asarray(res.model.status).astype(int)))
        if not same:
            raise ValueError("ph_test: df is not the data frame given to cox (the same rows in the same order): pass "
                             "that df, before any filter, sort or dropna")
    else:
        d = df.dropna(subset=[duration, event])
    sch = np.asarray(res.schoenfeld_residuals)
    ev = d[event].astype(int).to_numpy() == 1
    t = d[duration].astype(float).to_numpy()
    names = res.model.exog_names
    rows = []
    for j, nm in enumerate(names):
        r = sch[:, j]
        m = ev & np.isfinite(r)
        tt = stats.rankdata(t[m]) if transform == "rank" else (np.log(t[m]) if transform == "log" else t[m])
        rho, p = stats.pearsonr(r[m], tt)
        rows.append({"covariate": nm, "rho": rho, "p": p, "PH_violated_5%": p < 0.05})
    tab = pd.DataFrame(rows).set_index("covariate")
    if show:
        print("\nProportional-hazards check (Schoenfeld residuals vs time)")
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
    return tab


def person_period(df: pd.DataFrame, id: str, duration: str, event: str, interval: float = 1.0) -> pd.DataFrame:
    """Expand spells to one row per unit and period at risk (discrete-time hazard).

    Returns a DataFrame (v2.7.3: columns exact), one row per unit and period at risk, index 0..N-1:
      columns: the id column (named as id), then "period" (1, 2, …, ceil(duration / interval), at least 1) and "y" (1
              only in the last period of a spell that ended in the event, else 0), then every other column of df
              except duration and event (already merged on id: no need to merge df again)
    A repeated id, a column (the id included) already named "period" or "y", or a missing, infinite or negative duration
    raises ValueError (v2.7.3).
    Example (r = the result): r["y"].sum(); r["period"].max()

    Then estimate e.g. smf.logit("y ~ C(period) + x", pp) or a cloglog GLM; time-varying
    covariates can be merged on (id, period)."""
    # v2.7.3 (review r1-B B5, B6, N5): a repeated id multiplied the rows in the merge and counted events twice; a
    # duration of 0 lost its event (y = 0 in period 1); iterrows turned an integer id into a float; columns already
    # named "period" or "y" came back as period_x/period_y
    if df[id].duplicated().any():
        raise ValueError(f"{id!r} has repeated values: person_period expects one row (one spell) per unit; give each "
                         "spell its own id")
    clash = [c for c in ("period", "y") if c in df.columns and c not in (duration, event)]   # r2 R5: id too
    if clash:
        raise ValueError(f"df already has column(s) {clash}: rename them first (person_period adds 'period' and 'y')")
    durs = df[duration].astype(float)
    if not np.isfinite(durs).all() or (durs < 0).any():   # r2 R6, r3 Q5: negative, NaN or inf
        raise ValueError(f"{duration!r} has missing, infinite or negative values: fix or drop those rows first")
    rows = []
    for uid, dur, ev in zip(df[id].tolist(), df[duration].astype(float).tolist(), df[event].tolist()):
        last = max(int(np.ceil(dur / interval)), 1)
        for p in range(1, last + 1):
            rows.append({id: uid, "period": p, "y": int(ev == 1 and p == last)})
    pp = pd.DataFrame(rows, columns=[id, "period", "y"])
    return pp.merge(df.drop(columns=[duration, event]), on=id, how="left")
