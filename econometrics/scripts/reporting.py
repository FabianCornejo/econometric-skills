"""
Publication-style regression tables (the Python counterpart of Stata's outreg2/esttab):
several models side by side, coefficients with standard errors below, significance
stars, fixed-effects indicator rows, N and fit statistics, exported to Markdown,
Excel, LaTeX or Word-friendly HTML.

Works with statsmodels (OLS/WLS/GLM/Logit/Probit/PHReg/margins), linearmodels
(PanelOLS, IV2SLS, ...) and plain DataFrames with columns coef/se/p.

Functions
---------
coef_table(result)                       Series-friendly coef/se/p for one model
regression_table(models, ...)            the side-by-side table (DataFrame of strings)
export_table(tab, path)                  .md / .xlsx / .tex / .html by extension
rescale_hint(result, X)                  flags coefficients that need unit rescaling (1e-06 etc.)

Reproducibility and verification
--------------------------------
study_card(path, **fields)               the study card written to a file with time and sha256 BEFORE estimating;
                                         changes only with amend=True and a reason (kept in the file)
run_manifest(data, files, seed, ...)     data and file hashes, package and skill versions, seed, platform, the study
                                         card's hash: what another person needs to reproduce a number (JSON-ready dict)
cross_check(estimates, se, ...)          the same quantity computed by independent routes: agreement table
                                         and a warning when they differ by more than tol_se standard errors
deliverable_check(scripts)               reads the scripts of a delivery (it does not run them): a listed sandbox path
                                         or the versioned plugin-cache folder in the text, and a call to run_manifest
                                         in each script that no other script of the delivery imports
"""
from __future__ import annotations

import ast
import codecs
import hashlib
import io
import unicodedata
import json
import os
import platform
import re
import sys
import tokenize
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import _console  # noqa: F401  (Windows-safe console output, see _console.py)

SKILL_VERSION = "2.12.30"
_PACKAGES = ("numpy", "pandas", "scipy", "statsmodels", "linearmodels", "arch", "scikit-learn")


LEVELS = ("warning", "notice")


_CODE_FORM = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*\Z")


def _finding(level: str, message: str, action: str, code: str | None = None) -> dict:
    """One entry of `warnings` in the output of functions added from v2.7.0 on (T3): what was found,
    how serious it is ("warning": the number may mislead if read as it is; "notice": context the reader
    needs) and what to do about it. Relay all three to the user.

    code (v2.12.26): a short name of the kind of finding ("card_missing"), lower case with underscores, that stays
    the same when the message is reworded, so that a test, a grader or a reader's own script can tell findings
    apart without matching text. The key "code" is in the dict only when a code is given: a function that passes
    none returns the three keys it always did."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    out = {"level": level, "message": message, "action": action}
    if code is not None:
        if not isinstance(code, str) or not _CODE_FORM.match(code):
            raise ValueError("code must be a short name in lower case with underscores, like 'card_missing'")
        out["code"] = code
    return out


def _out(text: str = "") -> None:
    """print() for the functions of this module that report findings (v2.12.27). A line the output stream cannot
    encode is printed with the characters it lacks as escapes instead of raising: a file name with a byte that is
    not UTF-8, which Python holds as a lone surrogate, comes out as "an\\udce1lise.py" on a strict UTF-8 stream, where
    print() raised UnicodeEncodeError and the function stopped before returning. Any other line prints as before. The
    escapes are those of the stream's encoding (UTF-8 when the stream names none, ASCII when the name it gives is not
    a codec). Where print() does not raise, nothing changes: with the C locale Python writes such a byte as it is. A
    stream that copies to two places may get the line twice in the first, once cut and once escaped."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            escaped = str(text).encode(enc, "backslashreplace").decode(enc)
        except (LookupError, TypeError):        # the stream's `encoding` is not the name of a codec
            escaped = str(text).encode("ascii", "backslashreplace").decode("ascii")
        print(escaped)


def _print_findings(warnings_: list, indent: str = "  ") -> None:
    """Print findings (dicts from `_finding`, or plain strings from older functions) with level and action, and the
    finding's code on a third line when it has one (v2.12.26; the first two lines are the ones of earlier versions)."""
    for w in warnings_ or []:
        if isinstance(w, dict):
            _out(f"{indent}{w['level'].upper()}: {w['message']}")
            _out(f"{indent}  action: {w['action']}")
            if w.get("code"):
                _out(f"{indent}  code: {w['code']}")
        else:
            _out(f"{indent}WARNING: {w}")


_QUIET_MAX = 5              # with show=False, the texts of one code that a function prints in full in a process
_QUIET_SHOWN: dict = {}     # (function, code) -> {(message, action): None}: those texts, in the order they were printed
if hasattr(os, "register_at_fork"):          # a process started by fork has printed nothing itself: it starts empty,
    os.register_at_fork(after_in_child=_QUIET_SHOWN.clear)                   # as a new interpreter does


def _report_findings(func: str, warnings_: list, show: bool, indent: str = "  ") -> None:
    """What study_card, run_manifest, deliverable_check and cross_check print about their findings (v2.12.27). With
    show=True, each finding in full, as before. With show=False a finding is not silent either: the call prints one
    line with the function, the number of findings and the code of each, and under it, in full, each finding whose
    text (message and action) this function had not yet printed in full with show=False in this process, up to
    `_QUIET_MAX` different texts of one code. In the line, a finding whose text was already printed is marked with
    its level and "same text in full earlier in this process", and one past that number with its level and "not in
    full"; a line with a mark ends by saying where the finding is (the returned `warnings`) and what prints it (a
    call with show=True). So three checks that disagree on three estimates print three findings, and a loop of 2000
    calls prints 2000 lines and at most five findings of a code. The text is the message and the action because one
    finding, `check_weak`, has the number of the call (the spread) in its action. The same text from another file of
    the same name counts as printed: the mark speaks of the words. A finding without a code is always printed in
    full. The texts are recorded after they were printed, each once (the record is the keys of a dict, so two threads
    that print one text leave one entry). With no finding and show=False nothing is printed. Until v2.12.26
    show=False printed nothing at all, and a finding was then only in the returned `warnings` (and in the manifest
    file)."""
    if show:
        _print_findings(warnings_, indent)
        return
    if not warnings_:
        return
    full, parts, new, earlier, past = [], [], {}, False, False
    for w in warnings_:
        code = w.get("code") if isinstance(w, dict) else None
        if code is None:
            full.append(w)
            parts.append("no code")
            continue
        key, text = (func, code), (w["message"], w["action"])
        if text in _QUIET_SHOWN.get(key, ()):
            earlier = True
            parts.append(f"{code} ({w['level'].upper()}, same text in full earlier in this process)")
        elif text in new.get(key, ()) or len(_QUIET_SHOWN.get(key, ())) + len(new.get(key, ())) < _QUIET_MAX:
            full.append(w)
            parts.append(code)
            new.setdefault(key, {})[text] = None
        else:
            past = True
            parts.append(f"{code} ({w['level'].upper()}, not in full)")
    _out(f"{indent}{func} (show=False): {len(warnings_)} finding(s): " + ", ".join(parts)
         + (f"; not in full: past the {_QUIET_MAX} texts of one code that a function prints in full in a process" if past else "")
         + ("; a finding not in full here is in the returned warnings, and a call with show=True prints it"
            if earlier or past else ""))
    _print_findings(full, indent)
    for key, texts in new.items():
        _QUIET_SHOWN.setdefault(key, {}).update(texts)


COEF_TABLE_ACCEPTS = ("a fitted statsmodels or linearmodels result (or statsmodels marginal effects), an arch result, "
                      "a result of this skill (the dict of estimation.mle, nls, gmm, emm or indirect_inference, or "
                      "its \"table\"; estimation.delta_method; survival.cox; "
                      "specification.standardized_coefficients), or a DataFrame with columns coef (or estimate), se "
                      "and p")


def _own_table(res):
    """The coefficient table inside a result of the skill: the dict's "table", or the frame itself (v2.12.15)."""
    if isinstance(res, dict) and isinstance(res.get("table"), pd.DataFrame):
        return res["table"]
    return res if isinstance(res, pd.DataFrame) else None


def coef_table(res) -> pd.DataFrame:
    """Uniform coef/se/p table from different result objects: COEF_TABLE_ACCEPTS lists them.

    v2.12.15: the tables of the skill's own estimators (columns estimate, se, p) and arch results are read, a model
    fitted on arrays keeps the names of its parameters (a SARIMAX on a numpy array had rows 0 and 1), and anything
    else is refused with a ValueError that says what is accepted (before: an AttributeError or a KeyError from
    pandas, also for the table of estimation.mle). Refused too (review r1): a result with one set of coefficients per
    equation or outcome (MNLogit, VAR: params is a table), and one whose parameters have names of another length
    (MixedLM fitted on arrays); both came out as rows 0, 1, 2, ... that no reader can tell apart."""
    own = _own_table(res)
    if own is not None:
        first = "coef" if "coef" in own.columns else "estimate"
        missing = [c for c in (first, "se", "p") if c not in own.columns]
        if missing:
            raise ValueError(f"this DataFrame has no column {' or '.join(missing)} (columns: {list(own.columns)}). "
                             f"The table takes {COEF_TABLE_ACCEPTS}")
        return own[[first, "se", "p"]].rename(columns={first: "coef"})
    if hasattr(res, "summary_frame") and hasattr(res, "margeff"):           # statsmodels margins
        f = res.summary_frame()
        return pd.DataFrame({"coef": f.iloc[:, 0], "se": f.iloc[:, 1], "p": f.iloc[:, 3]})
    params = getattr(res, "params", None) if not isinstance(res, (dict, str, bytes)) else None
    se = None
    for attr in ("std_errors", "bse", "std_err"):                           # linearmodels, statsmodels, arch
        try:
            se = getattr(res, attr, None)
        except Exception:  # noqa: BLE001  (statsmodels wrappers raise their own errors for a missing attribute)
            se = None
        if se is not None:
            break
    try:
        p = getattr(res, "pvalues", None) if params is not None else None
    except Exception:  # noqa: BLE001
        p = None
    if params is None or se is None or p is None:
        why = ("a function such as survival.cox returns (result, table): pass one of the two" if isinstance(res, tuple)
               else "a penalised fit (fit_regularized) has no standard errors" if "Regularized" in type(res).__name__
               else "for a lifelines fitter use survival.cox, or pass fitter.summary with its columns renamed to coef, "
               "se and p" if (type(res).__module__ or "").startswith("lifelines")
               else "it has no coefficients with standard errors and p-values that this function can read")
        raise ValueError(f"cannot make a coefficient table from {type(res).__name__}: {why}. The table takes "
                         f"{COEF_TABLE_ACCEPTS}")
    if np.ndim(params) == 2 and np.shape(params)[1] == 1:      # one equation kept as a table (a binary MNLogit)
        params, se, p = (v.iloc[:, 0] if isinstance(v, pd.DataFrame) else np.asarray(v).reshape(-1)
                         for v in (params, se, p))
    if np.ndim(params) != 1:
        shape = " x ".join(str(d) for d in np.shape(params)) or "a single number"
        raise ValueError(f"cannot make a coefficient table from {type(res).__name__}: it has one set of coefficients "
                         f"per equation or outcome (params is {shape}). Make "
                         "one column per equation: pass a DataFrame with columns coef, se and p taken from one "
                         "column of res.params, res.bse and res.pvalues")
    if isinstance(params, pd.Series) and list(params.index) == list(range(len(params))):
        # a Series without names (ETSModel fitted on a Series): the model may have them (review r2, R7)
        cand = getattr(getattr(res, "model", None), "param_names", None)
        if cand is not None and len(cand) == len(params):
            params, se, p = (pd.Series(np.asarray(v).ravel(), index=list(cand)) for v in (params, se, p))
    if not isinstance(params, pd.Series):
        k = int(np.size(params))
        model = getattr(res, "model", None)
        names, seen = None, []
        for cand in (getattr(model, "param_names", None), getattr(model, "exog_names", None)):
            if cand is not None and len(cand) == k:
                names = list(cand)
                break
            if cand is not None:
                seen.append(len(cand))
        if names is None and seen:
            raise ValueError(f"cannot make a coefficient table from {type(res).__name__}: it has {k} parameters and "
                             f"the model fitted on arrays names {' or '.join(str(m) for m in seen)} of them, so the "
                             "rows cannot be labelled. Fit it on a DataFrame or with a formula, or pass a DataFrame "
                             "with columns coef, se and p and the names in the index")
        params, se, p = (pd.Series(np.asarray(v).ravel(), index=names) for v in (params, se, p))
    return pd.DataFrame({"coef": params, "se": se, "p": p})


def _stars(p, levels=(0.01, 0.05, 0.1)):
    return "***" if p < levels[0] else "**" if p < levels[1] else "*" if p < levels[2] else ""


def _fmt(v, digits):
    if not np.isfinite(v):
        return "inf" if v == np.inf else "-inf" if v == -np.inf else ""
    a = abs(v)
    if a != 0 and (a < 10 ** (-digits) or a >= 1e6):
        return f"{v:.{digits - 1}e}"
    return f"{v:.{digits}f}"


def _fit_stats(res):
    out = {}
    n = res.get("n") if isinstance(res, dict) else getattr(res, "nobs", None)
    if isinstance(res, (dict, pd.DataFrame)):
        return {"Observations": f"{int(n):,}"} if n is not None else out
    if n is not None:
        out["Observations"] = f"{int(n):,}"
    for attr, lab in (("rsquared_adj", "Adj. R-squared"), ("rsquared", "R-squared"),
                      ("prsquared", "Pseudo R-squared")):
        v = getattr(res, attr, None)
        if v is not None and not callable(v):
            try:
                out[lab] = f"{float(v):.3f}"
            except (TypeError, ValueError):
                pass
    return out


# v2.12.12: the type of standard error each result records, in words (_SE_WORDS: linearmodels; _SE_WORDS_SM:
# statsmodels). statsmodels: cov_type (and cov_kwds for the HAC
# lags); its marginal effects: the cov_type of the model they come from. linearmodels IV: cov_type and cov_config;
# linearmodels panel models (PanelOLS, RandomEffects, PooledOLS, BetweenOLS, FirstDifferenceOLS): only the private
# _cov_type ("kernel" is stored as "Driscoll-Kraay"). Results of the skill (survival.cox,
# specification.standardized_coefficients) record se_type themselves, as an attribute or in DataFrame.attrs.
_SE_WORDS = {"unadjusted": "conventional (non-robust)",
             "homoskedastic": "conventional (non-robust)",
             "robust": "heteroskedasticity-robust", "heteroskedastic": "heteroskedasticity-robust",
             "cluster": "cluster-robust", "clustered": "cluster-robust", "driscoll-kraay": "Driscoll-Kraay"}
# statsmodels: "robust" means another sandwich in each model that uses it (GEE: by group; SARIMAX: QML), so it has no
# word here (review r1 of v2.12.12, S1-2)
_SE_WORDS_SM = {"nonrobust": "conventional (non-robust)", "cluster": "cluster-robust"}


def _se_type(res) -> str | None:
    """The type of standard error a result records, in words ("heteroskedasticity-robust (HC3)"), or None when it
    records none (a coef/se/p DataFrame from elsewhere, an object this function does not know)."""
    own = _own_table(res)
    if own is not None:
        v = own.attrs.get("se_type")
        return v if isinstance(v, str) and v else None
    if isinstance(res, dict):
        return None
    v = getattr(res, "se_type", None)                              # set by the skill's own functions
    if isinstance(v, str) and v:
        return v
    if hasattr(res, "margeff") and hasattr(res, "results"):        # statsmodels marginal effects
        res = res.results
    mod = type(res).__module__ or ""
    if mod.startswith("arch"):                                     # v2.12.15; the words are those of arch's own fit()
        return {"robust": "robust (Bollerslev-Wooldridge sandwich)",
                "classic": "model-based (information matrix equality assumed)"}.get(str(getattr(res, "cov_type", "")))
    if mod.startswith("linearmodels"):
        ct = getattr(res, "cov_type", None)
        if not isinstance(ct, str):
            ct = getattr(res, "_cov_type", None)                   # panel models keep it only here
        if not isinstance(ct, str):
            return None
        key = ct.lower()
        if key == "kernel":
            cfg = getattr(res, "cov_config", None) or {}
            kern, bw = cfg.get("kernel"), cfg.get("bandwidth")
            det = ", ".join(x for x in (f"{kern} kernel" if kern else "", f"bandwidth {bw:g}"
                                        if isinstance(bw, (int, float)) else "") if x)
            return "HAC" + (f" ({det})" if det else "")
        return _SE_WORDS.get(key)
    if mod.startswith("statsmodels"):
        # only classes whose fit() honours cov_type (review r1 of v2.12.12): QuantReg writes "nonrobust" whatever its
        # vcov, GEE writes "robust" for a cluster sandwich, SARIMAX "robust" for a QML one. The exact class, because
        # QuantReg is a RegressionModel and GEE a GLM; any other class gives the neutral note.
        from statsmodels.regression.linear_model import OLS, WLS, GLS, GLSAR
        from statsmodels.genmod.generalized_linear_model import GLM
        from statsmodels.discrete.discrete_model import DiscreteModel
        model = getattr(res, "model", None)
        if not (type(model) in (OLS, WLS, GLS, GLSAR, GLM) or isinstance(model, DiscreteModel)):
            return None
        ct = getattr(res, "cov_type", None)
        if not isinstance(ct, str):
            return None
        if ct.upper() in ("HC0", "HC1", "HC2", "HC3"):
            # GLM and the discrete models compute HC0 whatever HCk is asked, and keep the name asked (review r2 of
            # v2.12.12, S1-1: a Logit asked HC1 or HC3 gives the HC0 standard error, checked by hand)
            hc = ct.upper() if type(model) in (OLS, WLS, GLS, GLSAR) else "HC0"
            return f"heteroskedasticity-robust ({hc})"
        if ct.upper() == "HAC":
            lags = (getattr(res, "cov_kwds", None) or {}).get("maxlags")
            return "HAC" + (f" ({lags} lags)" if lags is not None else "")
        return _SE_WORDS_SM.get(ct.lower())
    return None


def _se_note(types: dict) -> list:
    """The note under regression_table from {column: se type or None}: one line when every column has the same type
    (or none records one); otherwise a heading and one line per column (v2.12.15: one line with every column made
    the Markdown table three times as wide, 158 characters against 51 with three columns)."""
    vals = list(types.values())
    if vals and all(v is not None for v in vals) and len(set(vals)) == 1:
        return [f"{vals[0][0].upper()}{vals[0][1:]} standard errors in parentheses"]
    if not any(vals):
        return ["Standard errors in parentheses (type not recorded: state it in the text)"]
    return ["Standard errors in parentheses:"] + [
        f"{k}: {v if v else 'type not recorded (state it in the text)'}" for k, v in types.items()]


def regression_table(models: dict, keep: list[str] | None = None, labels: dict | None = None,
                     fe_rows: dict[str, list[str]] | None = None, exponentiate: bool = False,
                     digits: int = 3, se_note: str | None = None,
                     extra_rows: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """models: {"(1) Base": res1, "(2) + controls": res2, ...}
    keep: coefficient names to show, in order (others, e.g. FE dummies, are hidden).
    labels: {"np.log(price)": "Log price"}.
    fe_rows: {"Year FE": ["YES", "YES", "NO"], ...} — say YES only where the FE is in the model.
    exponentiate: report exp(coef) (odds/hazard ratios) with delta-method SE = exp(b)*se.
    se_note: the note on the standard errors. None (default, v2.12.12) writes it from what each result records: one
    type for all columns ("Heteroskedasticity-robust (HC3) standard errors in parentheses"), one per column when they
    differ (v2.12.15: "Standard errors in parentheses:" and then one row per column, "(1): …"; before, all in one
    row), and "type not recorded: state it in the text" for a result that records none (a coef/se/p DataFrame from
    elsewhere). Before v2.12.12 the default said "Robust" whatever the standard errors were. A text given here is
    printed as it is (say the cluster variable, for example); a list of texts gives one row each. The values of
    fe_rows and extra_rows are read by position, one per model in the models' order (also when given as a Series).
    A coefficient without a standard error (NaN: see the warnings of the estimate) shows "(n/a)" under it, and a
    note row says what that means (v2.12.15; it was "()").
    Returns a DataFrame of strings; tab.attrs["se_types"] = {column: type in words or None}, what each result
    records, also when se_note is given (read the types there, not from a row of the table); tab.attrs["se_note"] is
    the list of note rows.
    Each model is anything coef_table takes (COEF_TABLE_ACCEPTS; v2.12.15: also the results of estimation.mle, nls,
    gmm, emm, indirect_inference and delta_method, and arch results). v2.12.15: refused with a ValueError that says
    why: models that is not a dict with at least one entry, a name in keep that no model has, and fe_rows or
    extra_rows with a number of values other than the number of models (before: an empty table, a blank row, a NaN
    cell)."""
    if not isinstance(models, dict) or not models:
        raise ValueError('models must be a dict {"(1) column title": result, ...} with at least one entry')
    tabs = {}
    for k, v in models.items():
        try:
            tabs[k] = coef_table(v)
        except ValueError as e:
            raise ValueError(f"column {k!r}: {e}") from None
    se_types = {k: _se_type(v) for k, v in models.items()}
    names = keep or list(dict.fromkeys(n for t in tabs.values() for n in t.index))
    absent = [n for n in names if not any(n in t.index for t in tabs.values())]
    if absent:
        have = list(dict.fromkeys(n for t in tabs.values() for n in t.index))
        raise ValueError(f"keep has name(s) that no model has: {absent}. The models have {have}")
    for lab, vals in {**(fe_rows or {}), **(extra_rows or {})}.items():
        if isinstance(vals, (str, bytes)) or not hasattr(vals, "__len__") or len(vals) != len(models):
            raise ValueError(f"the row {lab!r} needs a list with one value per model ({len(models)}); got {vals!r}")
    rows, no_se = [], False
    for nm in names:
        r1, r2 = {"": (labels or {}).get(nm, nm)}, {"": ""}
        for k, t in tabs.items():
            if nm in t.index:
                b, s, p = t.loc[nm, ["coef", "se", "p"]]
                missing = bool(pd.isna(s))                    # the se as estimated, before any transformation
                no_se = no_se or missing
                if exponentiate:
                    b, s = np.exp(b), np.exp(b) * s
                r1[k] = _fmt(b, digits) + _stars(p)
                r2[k] = "(n/a)" if missing else f"({_fmt(s, digits)})" if pd.notna(s) else ""
            else:
                r1[k] = r2[k] = ""
        rows += [r1, r2]
    rows.append({"": "", **{k: "" for k in models}})
    stats_ = {k: _fit_stats(v) for k, v in models.items()}
    for lab in ("Observations", "R-squared", "Adj. R-squared", "Pseudo R-squared"):
        if any(lab in s for s in stats_.values()):
            rows.append({"": lab, **{k: stats_[k].get(lab, "") for k in models}})
    for lab, vals in {**(fe_rows or {}), **(extra_rows or {})}.items():
        rows.append({"": lab, **dict(zip(models, list(vals)))})
    note = (_se_note(se_types) if se_note is None
            else [se_note] if isinstance(se_note, (str, bytes)) or not hasattr(se_note, "__iter__")
            else [str(x) for x in se_note])
    if no_se:
        note = note + ["(n/a): no standard error; the warnings of that estimate say why"]
    for line in note:
        rows.append({"": line, **{k: "" for k in models}})
    rows.append({"": "*** p<0.01, ** p<0.05, * p<0.1", **{k: "" for k in models}})
    out = pd.DataFrame(rows).set_index("")
    out.attrs["se_types"] = se_types
    out.attrs["se_note"] = note
    return out


def export_table(tab: pd.DataFrame, path: str):
    p = str(path).lower()
    if p.endswith(".md"):
        open(path, "w", encoding="utf-8").write(tab.to_markdown())
    elif p.endswith(".xlsx"):
        from setup_env import require_extra   # optional openpyxl: one clear line if missing (v2.3.6)
        require_extra("excel", "Writing an .xlsx table")
        tab.to_excel(path)
    elif p.endswith(".tex"):
        open(path, "w", encoding="utf-8").write(tab.to_latex(escape=True))
    elif p.endswith(".html"):
        open(path, "w", encoding="utf-8").write(tab.to_html())
    else:
        tab.to_csv(path)
    return path


def rescale_hint(res, X: pd.DataFrame | None = None) -> pd.DataFrame:
    """Coefficients like 4.6e-05 are unreadable: rescale the regressor (R$ → R$ thousand,
    per capita → per 1,000 inhabitants) so the coefficient is a meaningful change.
    Flags a coefficient with |coef| below 1e-3 or above 1e4 (the rule is on |coef| alone, not on |coef × SD(x)|;
    v2.12.10: the docstring said the latter) and suggests the power of 10, k = round(-log10 |coef|), that brings it
    near 1. With X, "effect_of_1sd" is coef × SD(x) (ddof 1), the change in y for one SD of x, often the easier number
    to read; without X, sd_x and effect_of_1sd are NaN."""
    t = coef_table(res)
    rows = []
    for nm, r in t.iterrows():
        sd = float(X[nm].std()) if X is not None and nm in X else np.nan
        mag = abs(r["coef"])
        if mag and (mag < 1e-3 or mag > 1e4):
            k = int(np.round(-np.log10(mag)))
            rows.append({"variable": nm, "coef": r["coef"], "sd_x": sd,
                         "suggest": f"express {nm} in units of 10^{k} (coefficient becomes coef × 10^{k})" if k > 0 else f"multiply {nm} by 10^{-k}",
                         "effect_of_1sd": r["coef"] * sd if np.isfinite(sd) else np.nan})
    return pd.DataFrame(rows)


def _hash_frame(df: pd.DataFrame) -> str:
    """Content hash of a DataFrame: values, index, column names and dtypes (row order matters)."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    h.update(json.dumps([str(t) for t in df.dtypes]).encode())
    return h.hexdigest()


CARD_FIELDS = ("question", "estimand", "design", "assumption", "y", "treatment", "X", "W", "Z", "data", "threats",
               "robustness_plan", "alpha", "family_of_tests", "horizon", "loss", "benchmarks", "window", "mde")
CARD_REQUIRED = ("question", "estimand", "design")

# v2.8.1: names an agent or a user writes for a standard field (the D6 validation of v2.8.0 wrote the first three
# from the prose of SKILL.md). Keys are compared after _card_key(); the card itself is never renamed. Only names that
# mean one field in every design (reviews r1, r2 and r3): "control" and "controls" (the control group in a
# case-control study?), "covariates" (X in a heterogeneity study, W elsewhere), "treated" (the treated group?),
# "benchmark" (the covariate of a sensitivity benchmark, a market index? review r4, S2-2),
# "level" (cluster level?), "exposure" (a portfolio's exposure?), "source", "risks", "family" and "tests" are left
# out on purpose, and no suggestion comes from a spelling that only looks close ("estimador" is not "estimand").
CARD_SYNONYMS = {
    "identifyingassumption": "assumption", "identificationassumption": "assumption", "assumptions": "assumption",
    "keyassumption": "assumption",
    "identificationstrategy": "design", "researchdesign": "design", "researchquestion": "question",
    "treat": "treatment", "treatmentvariable": "treatment", "treatmentvar": "treatment", "intervention": "treatment",
    "robustness": "robustness_plan", "robustnesscheck": "robustness_plan", "robustnesschecks": "robustness_plan",
    "robustnessplans": "robustness_plan", "robustnesstests": "robustness_plan",
    "testsfamily": "family_of_tests", "testfamily": "family_of_tests", "familyoftest": "family_of_tests",
    "testfamilies": "family_of_tests", "multipletests": "family_of_tests",
    "outcome": "y", "outcomes": "y", "outcomevariable": "y", "outcomevar": "y", "dependentvariable": "y",
    "confounder": "W", "confounders": "W", "controlvariables": "W",
    "instruments": "Z", "instrument": "Z", "instrumentalvariable": "Z", "instrumentalvariables": "Z",
    "effectmodifier": "X", "effectmodifiers": "X",
    "significance": "alpha", "significancelevel": "alpha", "siglevel": "alpha", "alphalevel": "alpha",
    "minimumdetectableeffect": "mde", "mindetectableeffect": "mde", "forecasthorizon": "horizon",
    "lossfunction": "loss", "threat": "threats", "threatstovalidity": "threats",
    "validitythreats": "threats", "threatstoidentification": "threats", "dataset": "data", "datasource": "data",
    "datasources": "data",
    # v2.8.2 (review r4 of v2.8.1, S3-3): plurals and *_var forms of the same names
    "identifyingassumptions": "assumption", "identificationassumptions": "assumption", "keyassumptions": "assumption",
    "depvar": "y", "dependentvar": "y", "dependentvariables": "y", "outcomevars": "y", "outcomevariables": "y",
    "yvar": "y", "treatmentvars": "treatment", "treatmentvariables": "treatment", "controlvars": "W",
    "confoundingvariables": "W", "excludedinstruments": "Z", "instrumentvar": "Z", "instrumentvars": "Z",
    "instrumentvariables": "Z", "researchquestions": "question",
    # v2.12.15 (CARD-01): plain plurals of standard fields. Left out on purpose: x_var, w_vars, z_var (a regressor is
    # not always an effect modifier, a confounder or an instrument), mdes, windows and losses (rare)
    "treatments": "treatment", "questions": "question", "estimands": "estimand", "designs": "design",
    "datasets": "data", "horizons": "horizon",
}


def _card_key(name: str) -> str:
    """Lower case, letters and digits only: 'Identifying assumption' -> 'identifyingassumption'."""
    return "".join(ch for ch in unicodedata.normalize("NFC", str(name)).lower() if ch.isalnum())


def _card_target(name: str) -> str | None:
    """The standard field a non-standard name means, or None: the same key up to case and separators ("Robustness
    Plan" -> robustness_plan) or a name in CARD_SYNONYMS; no guess from spelling."""
    key = _card_key(name)
    return {_card_key(f): f for f in CARD_FIELDS}.get(key) or CARD_SYNONYMS.get(key)


def _card_suggestion(name: str, given) -> str | None:
    """The standard field to use instead of a non-standard name, or None. Never a field already in the card (that
    case is a merge, v2.8.2: see _card_target)."""
    cand = _card_target(name)
    return cand if cand is not None and cand not in given else None


def _merge_advice(names: list, target: str, fields: dict) -> str:
    """What to do with names that mean `target` when the card or the call already has `target`, or several names mean
    it (v2.8.2). A value equal to the one in `target` is dropped; anything else is put into `target` by the caller,
    who knows the content (a text, a number, a list): the advice never says how to combine, so following it loses
    nothing (reviews r1 S3-2 and r2 S2-2, S3-3, S3-4 of v2.8.2)."""
    who = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    if target in fields and all(_canonical(fields[n]) == _canonical(fields[target]) for n in names):
        return f"{who} repeat{'s' if len(names) == 1 else ''} {target}: drop {'it' if len(names) == 1 else 'them'}"
    return f"put the content of {who} into {target} (one field, nothing left out), then drop {'it' if len(names) == 1 else 'them'}"


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _card_hash(card: dict) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in card.items() if k != "sha256"})).hexdigest()


def _plain(x):
    """numpy scalars to Python numbers, for JSON (np.int64 and np.float64 alike)."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"{type(x).__name__} is not text, a number or a list")


def _read_card(path: Path) -> dict:
    """The card in `path`; ValueError with the reason if it is not a readable card (empty, not JSON, a folder)."""
    try:
        card = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"{path} could not be read as a study card ({type(e).__name__}: {e})") from None
    if not isinstance(card, dict) or not isinstance(card.get("fields"), dict):
        raise ValueError(f"{path} is not a study card written by reporting.study_card")
    return card


def _write_atomic(path: Path, text: str) -> None:
    import tempfile
    try:
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent if str(path.parent) else ".")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError as e:
        raise ValueError(f"the study card could not be written to {path} ({e})") from None


def _nfc(obj, strict: bool = True):
    """Texts (keys and values, in lists too) in Unicode NFC (v2.7.1): "café" typed with a combining accent (NFD, as some
    editors and macOS file names give it) and with a precomposed é is the same text, and must not make a re-run look like
    a changed plan."""
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, list):
        return [_nfc(x, strict) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kk = _nfc(k)
            if kk in out and strict:
                raise _NameClash(f"two study card fields are the same name once normalised (NFC): {k!r}")
            out[kk] = _nfc(v, strict)
        return out
    return obj


class _NameClash(ValueError):
    pass


def _blank(v) -> bool:
    """A required field must be text, or a list of texts, with something in it (0, False and [" "] are blank)."""
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, list):
        return not v or all(_blank(x) for x in v)
    return True


def study_card(path: str = "study_card.json", amend: bool = False, reason: str | None = None, show: bool = True,
               **fields) -> dict:
    """Write the study card (references/workflow.md §0) to a file BEFORE any estimate, with the time and a
    sha256 of its content, so that "design before data" and "declare the family of tests" can be checked
    afterwards: run_manifest(study_card=path) records the hash next to the results.
    show=False does not silence a finding (v2.12.27): the call prints one line with the code of each finding, and in full
    each finding whose message and action it had not printed yet, up to 5 of a code in a process; the rest is in `warnings`.

    Returns a dict (v2.7.2: keys exact):
      "path"           str
      "sha256"         str, the hash stored in the card (not that of the content if the card was edited by hand: a
                       warning says so)
      "created_utc"    str
      "fields"         dict, the card's fields (NFC when written by v2.7.1 or later)
      "amendments"     list of the amendments, each with its time and reason (run_manifest gives their count)
      "action"         str: "written", "unchanged" or "amended"
      "used"           dict, keys ["path", "action", "skill_version"]
      "warnings"       list of dicts with keys ["level", "message", "action", "code"] (code since v2.12.26); the codes
                       are "card_nonstandard_fields", "card_changed_by_hand" and "card_amend_without_change"

    fields: question, estimand, design (required, not blank); assumption, y, treatment, X, W, Z, data,
    threats, robustness_plan, alpha, family_of_tests, mde; for a forecast, horizon, loss, benchmarks and
    window. Values are text, finite numbers or lists (JSON; numpy numbers are converted). Other names are
    kept and reported as a notice, which names the standard field a name means when it is the same key up to case
    and separators or a listed synonym ("identifying_assumption (did you mean assumption?)", v2.8.1; never a field
    the card already has: a name that means a field the card has is told to merge into it, v2.8.2; no guess from
    spelling); nothing is renamed. Texts are
    compared and written in Unicode NFC (v2.7.1), so the same words
    typed with combining accents count as the same plan (a card already on file keeps its text as written, and the
    result's `fields` are the ones on file).

    Re-running the same script is safe: with the same fields the file is left untouched (same time, same
    hash). Different fields are refused, because a card that changes after the results are seen is no
    longer a plan (the refusal names the standard field a non-standard name means, v2.8.2); pass amend=True and a reason to change it: the previous version, its skill version and
    the reason are kept in the file's `amendments`, never deleted, and the manifest reports them. A card
    edited by hand (stored hash different from the content) is reported; amending it records that it had
    been edited by hand, and run_manifest keeps reporting it.

    What the card can and cannot show: the hash catches an edit made outside this function and the
    amendment log keeps every recorded change; it does not stop a deliberate rewrite (anyone can recompute
    a hash or delete the file). It is evidence of order for an honest workflow; for a third party, share
    the card (or commit it to version control) before estimating.

    Returns path, sha256, created_utc, fields, amendments, `used` and `warnings` (level, message, action, code; the
    three codes are in the block above).

    show (v2.12.27): True prints the card and each finding. With show=False the card is not printed and a finding is
    still not silent: the call prints one line, `study_card (show=False): N finding(s): <codes>`, and under it, in full
    (level, message, action, code), each finding whose text (message and action) this function had not yet printed in
    full with show=False in the process, up to 5 different texts of one code. In the line, a finding whose text was
    already printed is marked with its level and "same text in full earlier in this process" (the same words: the mark
    does not tell two files of one name apart), and one past the 5 with its level and "not in full"; the line then ends
    by saying that such a finding is in the returned `warnings` and that a call with show=True prints it, as it prints
    every finding every time. Every finding is in `warnings` either way, and a call with no finding prints nothing. A
    process started by fork starts its own count. Until v2.12.26 show=False printed nothing."""
    p = Path(path)
    try:
        fields = _nfc(json.loads(json.dumps(fields, default=_plain, allow_nan=False)))
    except _NameClash:
        raise
    except (TypeError, ValueError) as e:
        raise ValueError(f"study card fields must be text, finite numbers or lists: {e}") from None
    missing = [f for f in CARD_REQUIRED if _blank(fields.get(f))]
    if missing:
        raise ValueError(f"the study card needs {', '.join(missing)} (question, estimand and design are required and "
                         "cannot be blank)")
    warns = []
    extra = sorted(set(fields) - set(CARD_FIELDS))
    if extra:
        sugg = {f: _card_suggestion(f, fields) for f in extra}
        # v2.8.2 (review r4 of v2.8.1, S3-2): a name that means a field the card already has is told to merge
        dup = {f: _card_target(f) for f in extra if not sugg[f] and _card_target(f) in fields}
        named = [f"{f} (did you mean {sugg[f]}?)" if sugg[f] else f for f in extra]
        msg = f"non-standard study card fields kept as given: {', '.join(named)}"
        for target in sorted(set(dup.values())):
            same = [f for f in extra if dup.get(f) == target]
            names = same[0] if len(same) == 1 else f"{', '.join(same[:-1])} and {same[-1]}"
            msg += (f"; {names} {'looks' if len(same) == 1 else 'look'} like {target}, which the card already has: "
                    + _merge_advice(same, target, fields))
        for target in sorted({v for v in sugg.values() if v}):
            same = [f for f in extra if sugg[f] == target]
            if len(same) > 1:   # reviews r1 S3-3 and r2 S3-6
                msg += (f"; {', '.join(same[:-1])} and {same[-1]} all mean {target}: merge them into one "
                        f"{target} field")
        std = "The standard fields are " + ", ".join(CARD_FIELDS)
        if any(sugg.values()) or dup:   # reviews r2 S2-4, r3 S1-1, S2-1, S3-2; v2.8.2 (r4 S3-2)
            act = ("the card is already written with these names. To use a standard key, replace the study_card "
                   "call in the script (do not add a second one) with one that passes ALL the fields, each standard "
                   "key in place of the name above and names that mean the same field merged into one value, plus "
                   "amend=True and a reason that says the names changed and whether results had been seen (it is "
                   "recorded as an amendment); after it has run once, drop amend and reason. A field left out of "
                   "that call is dropped from the card and kept only in its amendments. Until then a standard field "
                   "left out stays empty. " + ("A name that looks like a field the card already has goes into that field's "
                   "value in the same call, not as a second key. " if dup else "") + std)   # review r4, S2-1 and S3-1
        else:
            act = ("check that these names are not standard fields spelled another way; non-standard fields are "
                   "kept as given. " + std)
        warns.append(_finding("notice", msg, act, code="card_nonstandard_fields"))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    action = "written"
    if p.exists():
        card = _read_card(p)
        intact = card.get("sha256") == _card_hash(card)
        same = _canonical(_nfc(card["fields"], strict=False)) == _canonical(fields)     # a card written before v2.7.1 may hold NFD
        if not intact:
            warns.append(_finding("warning", f"{p.name} was changed outside reporting.study_card (its stored hash does not "
                                  "match its content)", "say so in the report; restore the card from version control, or "
                                  "record the change with amend=True and a reason (the amendment notes the hand edit)",
                                  code="card_changed_by_hand"))
        if same and intact:
            action = "unchanged"
            if amend:
                warns.append(_finding("notice", "amend=True but the fields are the ones already on file: nothing to amend, "
                                      "the reason was not recorded", "pass amend=True only with the changed fields",
                                      code="card_amend_without_change"))
        elif not amend:
            if same:
                action = "unchanged"
            else:
                on_file = _nfc(card["fields"], strict=False)    # review r2 R5: a v2.7.0 card stays readable
                changed = sorted(k for k in set(on_file) | set(fields)
                                 if _canonical(on_file.get(k)) != _canonical(fields.get(k)))
                hand = (" The card on file was edited by hand (its hash does not match): if the script holds the plan "
                        "as written, restore it, or record the difference with amend=True and a reason." if not intact else "")
                # v2.8.2 (review r4 of v2.8.1, S3-4; review r1 of v2.8.2, S2-1, S2-2, S3-1): the suggestion is not lost
                # when the card is already on file. A name whose field the call also holds (or that another name of the
                # call also means) is to be merged, never renamed over it; "no amendment is needed" only when renaming
                # just the suggested names gives back the fields on file.
                tgt = {k: _card_target(k) for k in fields if k not in CARD_FIELDS and _card_target(k)}
                merge, rename = {}, {}
                for k in sorted(k for k in changed if k in tgt):
                    t = tgt[k]
                    if t in fields or sum(v == t for v in tgt.values()) > 1:
                        merge.setdefault(t, []).append(k)
                    else:
                        rename[k] = t
                parts = [f"{k} (did you mean {t}?)" for k, t in rename.items()]
                parts += [f"{ns[0] if len(ns) == 1 else ', '.join(ns[:-1]) + ' and ' + ns[-1]} "
                          f"{'looks' if len(ns) == 1 else 'look'} like {t}, also in this call or meant by another name: "
                          + _merge_advice(ns, t, fields) for t, ns in merge.items()]
                if parts:
                    renamed = {rename.get(k, k): v for k, v in fields.items()}
                    match = not merge and _canonical(renamed) == _canonical(on_file)
                    hint = (" Non-standard names among them: " + "; ".join(parts) + (
                        "; with the standard keys the fields are the ones on file, so no amendment is needed: use the "
                        "standard keys." if match else "; use the standard keys, with amend=True and a reason only if "
                        "the fields then differ from the card on file."))
                else:
                    hint = ""
                raise ValueError(f"{p} already holds a study card (created {card.get('created_utc')}) and these fields "
                                 f"differ: {', '.join(changed)}. A plan changed after seeing results is not a plan: pass "
                                 "amend=True and reason='...' to record the change." + hint + hand)
        else:
            if not (reason and str(reason).strip()):
                raise ValueError("amend=True needs a reason (why the plan changes, and whether results had been seen)")
            card.setdefault("amendments", []).append({
                "replaced_fields": card["fields"], "replaced_sha256": card.get("sha256"),
                "replaced_skill_version": card.get("skill_version"), "edited_by_hand_before": not intact,
                "amended_utc": now, "reason": str(reason)})
            card["fields"] = fields
            card["skill_version"] = SKILL_VERSION
            card["sha256"] = _card_hash(card)
            _write_atomic(p, json.dumps(card, indent=2, ensure_ascii=False))
            action = "amended"
    else:
        card = {"fields": fields, "created_utc": now, "skill_version": SKILL_VERSION, "amendments": []}
        card["sha256"] = _card_hash(card)
        _write_atomic(p, json.dumps(card, indent=2, ensure_ascii=False))
    out = {"path": str(p), "sha256": card["sha256"], "created_utc": card["created_utc"], "fields": card["fields"],
           "amendments": card.get("amendments", []), "action": action,
           "used": {"path": str(p), "action": action, "skill_version": SKILL_VERSION}, "warnings": warns}
    if show:
        _out(f"\nStudy card {action}: {p} (created {card['created_utc']}, sha256 {card['sha256'][:16]}…, "
             f"{len(out['amendments'])} amendment(s))")
        for k, v in card["fields"].items():
            _out(f"  {k}: {v}")
    _report_findings("study_card", warns, show)
    return out


def _typed_number(name: str, x):
    """A finite real number as a plain int or float; anything else is a ValueError that names the entry."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"values[{name}] must be a number, a list of numbers or a dict of numbers, not of type "
                         f"`{type(x).__name__}`")
    x = x.item() if isinstance(x, (np.integer, np.floating)) else x
    if isinstance(x, float) and not np.isfinite(x):
        raise ValueError(f"values[{name}] is {x}: only finite numbers can be recorded")
    return x


def _typed_values(values) -> dict:
    """v2.12.30: values= of run_manifest, checked; name -> {"value": as given, in plain types, "sha256": of its JSON}."""
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"values must be a dict (name -> number, list of numbers or dict of numbers), not of type "
                         f"`{type(values).__name__}`")

    def _names(pairs, where):
        named = {}
        for kk, vv in pairs:
            sk = str(kk)
            if sk in named:
                raise ValueError(f"{where} has two names that are the same as text ({named[sk][0]!r} and {kk!r}): "
                                 "give each value a name of its own")
            named[sk] = (kk, vv)
        return {sk: vv for sk, (_, vv) in named.items()}

    out = {}
    for key, v in _names(values.items(), "values").items():
        if isinstance(v, pd.Series) and not v.index.equals(pd.RangeIndex(len(v))):
            v = dict(v.items())                       # a Series with labels keeps them (r1 S3-1)
        if isinstance(v, dict):
            plain = {kk: _typed_number(f"{key!r}][{kk!r}", vv)
                     for kk, vv in _names(v.items(), f"values[{key!r}]").items()}
        elif isinstance(v, (list, tuple, pd.Series)) or (isinstance(v, np.ndarray) and v.ndim >= 1):
            if isinstance(v, np.ndarray) and v.ndim != 1:
                raise ValueError(f"values[{key!r}] must be one-dimensional, not of shape {v.shape}")
            plain = [_typed_number(f"{key!r}][{i}", vv) for i, vv in enumerate(list(v))]
        else:
            plain = _typed_number(repr(key), v)
        text = json.dumps(plain, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out[key] = {"value": plain, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return out


def run_manifest(data: dict | pd.DataFrame | None = None, files: list | None = None, seed=None,
                 results: dict | None = None, notes: str = "", path: str | None = None, show: bool = True,
                 study_card: str | None = None, simulated: bool = False, values: dict | None = None) -> dict:
    """What another person needs to reproduce a number: sha256 of every data set used (DataFrames
    by content, files byte by byte, numbers passed in values=), the versions of Python, the numerical packages and this
    skill, the random seed, the platform and the time, plus the headline results. Two runs that
    print the same hashes and versions should give the same numbers; if a number changes,
    compare manifests first. path='manifest.json' also writes it to disk.
    show=False does not silence a finding (v2.12.27): the call prints one line with the code of each finding, and in full
    each finding whose message and action it had not printed yet, up to 5 of a code in a process; the rest is in `warnings`.

    Returns a dict (v2.7.2: keys exact):
      "created_utc"    str, ISO time
      "skill_version"  str
      "python"         str
      "platform"       str
      "packages"       dict, package name -> version (None when not installed)
      "seed"           as passed
      "data"           dict, name -> keys ["sha256", "rows", "cols"] (a DataFrame alone is named "data")
      "files"          dict, path -> sha256 of the bytes, or "missing"
      "results"        dict, the results passed as plain numbers; of a dict value only "estimate", "se", "ci_low",
                       "ci_high", "p" and "n" are kept, and what JSON cannot hold becomes text
      "notes"          str
      "simulated"      bool
      "values"         dict, name -> keys ["value", "sha256"], values= as given and its sorted-JSON hash (v2.12.30)
      "study_card"     dict with keys ["path", "sha256", "sha256_recomputed", "intact", "created_utc", "amendments",
                       "amendment_reasons", "edited_by_hand"] ("amendments" a count here) when study_card= names a
                       card that can be read, else None (a missing or unreadable card is also a warning)
      "warnings"       list of dicts with keys ["level", "message", "action", "code"] (code since v2.12.26); the codes
                       are "card_missing", "card_unreadable", "card_changed_by_hand",
                       "card_hand_edit_before_amendment", "card_amended", "file_missing" and "no_source_file"

    Since v2.7.0: study_card='study_card.json' records the card's hash, creation time and amendments
    (reporting.study_card), and a card edited by hand is a warning; data passed without the source file
    in files= is a notice, because the DataFrame hash changes with any cleaning step and the file hash is
    what lets another person check they start from the same data; simulated=True says the data were
    simulated in the script (no file to hash: the seed reproduces them) and silences that notice. values= (v2.12.30)
    takes name -> a number, a list of numbers or a dict of numbers (a pandas Series with labels is kept as a dict
    of them) and keeps each as given, its type included (12 and 12.0 have different hashes), with the sha256 of its
    JSON with sorted keys and no spaces; a number that is not finite, a text or a bool there is an error, and so
    are two names that are the same as text. data= takes None, a DataFrame or a dict of DataFrames, and anything
    else there is an error. A path in
    files= that does not exist is recorded as "missing" and is a warning. A card that cannot be read is a
    warning, not an error, so the manifest is still written. Every finding is in `warnings`, with one of the seven
    codes of the block above (v2.12.26).

    show (v2.12.27): True prints the manifest and each finding. With show=False the manifest is not printed and a
    finding is still not silent: the call prints one line, `run_manifest (show=False): N finding(s): <codes>`, and under
    it, in full (level, message, action, code), each finding whose text (message and action) this function had not yet
    printed in full with show=False in the process, up to 5 different texts of one code. In the line, a finding whose
    text was already printed is marked with its level and "same text in full earlier in this process" (the same words:
    the mark does not tell two files of one name apart), and one past the 5 with its level and "not in full"; the line
    then ends by saying that such a finding is in the returned `warnings` and that a call with show=True prints it, as
    it prints every finding every time. Every finding is in `warnings` either way, and a call with no finding prints
    nothing. A process started by fork starts its own count. Until v2.12.26 show=False printed nothing.
    The file of path= is written either way, before anything is printed."""
    if not isinstance(simulated, (bool, np.bool_)):
        raise ValueError("simulated must be True or False")
    if data is None:
        frames = {}
    elif isinstance(data, pd.DataFrame):
        frames = {"data": data}
    elif isinstance(data, dict):
        frames = data
    else:
        raise ValueError(f"data must be a DataFrame or a dict of DataFrames (name -> DataFrame), not of type "
                         f"`{type(data).__name__}`; numbers the user typed go in values= (name -> number)")
    for k, v in frames.items():
        if not isinstance(v, pd.DataFrame):
            raise ValueError(f"data[{k!r}] is of type `{type(v).__name__}`, not a DataFrame: data= takes DataFrames; "
                             f"numbers the user typed go in values= (values={{{k!r}: ...}}), with no DataFrame and no file")
    typed = _typed_values(values)
    man = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "skill_version": SKILL_VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {},
        "seed": seed,
        "data": {k: {"sha256": _hash_frame(v), "rows": int(v.shape[0]), "cols": int(v.shape[1])}
                 for k, v in frames.items()},
        "files": {},
        "results": {},
        "notes": notes,
        "simulated": bool(simulated),
        "values": typed,
    }
    for p in _PACKAGES:
        try:
            man["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            man["packages"][p] = None
    for f in files or []:
        fp = Path(f)
        man["files"][str(f)] = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else "missing"
    for k, v in (results or {}).items():
        if isinstance(v, dict):
            v = {kk: vv for kk, vv in v.items() if kk in ("estimate", "se", "ci_low", "ci_high", "p", "n")}
        man["results"][k] = json.loads(json.dumps(v, default=lambda o: float(o) if np.isscalar(o) else str(o)))
    warns = []
    man["study_card"] = None
    if study_card is not None:
        cp = Path(study_card)
        card = None
        if not cp.is_file():
            warns.append(_finding("warning", f"study card {cp} {'is not a file' if cp.exists() else 'not found'}: the design "
                                  "cannot be shown to predate the results",
                                  "write it with reporting.study_card before estimating, or say in the report that there was none",
                                  code="card_missing"))
        else:
            try:
                card = _read_card(cp)
            except ValueError as e:
                card = None
                warns.append(_finding("warning", f"study card {cp} could not be read: {e}",
                                      "restore the card written by reporting.study_card, or say in the report that it is lost",
                                      code="card_unreadable"))
        if card is not None:
            recomputed = _card_hash(card)
            amends = card.get("amendments", [])
            man["study_card"] = {"path": str(cp), "sha256": card.get("sha256"), "sha256_recomputed": recomputed,
                                 "intact": card.get("sha256") == recomputed, "created_utc": card.get("created_utc"),
                                 "amendments": len(amends),
                                 "amendment_reasons": [f"{a.get('amended_utc')}: {a.get('reason')}" for a in amends],
                                 "edited_by_hand": [a.get("amended_utc") for a in amends if a.get("edited_by_hand_before")]}
            if not man["study_card"]["intact"]:
                warns.append(_finding("warning", f"study card {cp.name} was changed outside reporting.study_card after it was "
                                      "written (hash mismatch)", "report the plan as amended without a record, or restore it",
                                      code="card_changed_by_hand"))
            if man["study_card"]["edited_by_hand"]:
                warns.append(_finding("warning", "the study card had been changed by hand before the amendment(s) of "
                                      + ", ".join(man["study_card"]["edited_by_hand"]) + "; the replaced fields recorded "
                                      "there are the hand-edited ones, not necessarily the original plan",
                                      "say so in the report; the original plan is in version control or a shared copy, if any",
                                      code="card_hand_edit_before_amendment"))
            if amends:
                warns.append(_finding("notice", f"the study card was amended {len(amends)} time(s): "
                                      + "; ".join(man["study_card"]["amendment_reasons"]),
                                      "report each amendment and whether results had been seen before it",
                                      code="card_amended"))
    missing = [k for k, v in man["files"].items() if v == "missing"]
    if missing:
        warns.append(_finding("warning", f"file(s) not found, recorded as 'missing': {', '.join(missing)}",
                              "pass the path of the file the data were read from (relative to the folder the script runs in)",
                              code="file_missing"))
    if frames and not (files or []) and not simulated:
        warns.append(_finding("notice", "data were hashed as DataFrames but no source file was passed in files=",
                              "pass the file(s) the data were read from, files=[DATA_FILE], so the raw input can be checked "
                              "(simulated=True when the data were simulated in the script)", code="no_source_file"))
    man["warnings"] = warns
    if path:
        Path(path).write_text(json.dumps(man, indent=2))
    if show:
        _out(f"\nRun manifest (skill {SKILL_VERSION}, Python {man['python']}, seed {seed})")
        for k, v in man["data"].items():
            _out(f"  data {k}: {v['rows']}x{v['cols']}, sha256 {v['sha256'][:16]}…")
        for k, v in man["files"].items():
            _out(f"  file {k}: sha256 {v[:16]}…")
        for k, v in man["values"].items():
            _out(f"  values {k}: {_short(json.dumps(v['value']), 60)}, sha256 {v['sha256'][:16]}…")
        if man["study_card"]:
            sc = man["study_card"]
            _out(f"  study card {sc['path']}: sha256 {str(sc['sha256'])[:16]}…, created {sc['created_utc']}, "
                 f"{sc['amendments']} amendment(s){'' if sc['intact'] else ', CHANGED BY HAND'}")
        _out("  packages: " + ", ".join(f"{k} {v}" for k, v in man["packages"].items() if v))
    _report_findings("run_manifest", warns, show)
    return man


# ---------------------------------------------------------------------------------------------------------------
# v2.12.26: reading the scripts of a delivery. Two rules that can be read from a file with no judgment: none of the
# listed sandbox paths and no versioned plugin-cache folder in a delivered script, comments included, and a call to
# run_manifest in each script that no other script of the delivery imports. Each path below is one that was seen
# (in a Claude cloud session: /mnt/user-data, /mnt/skills, /mnt/project, /mnt/attach, /home/claude, /root/.claude,
# /tmp/claude-0; in saved Claude Code transcripts: the scratchpad on Windows) or is the one section 4 of SKILL.md
# names; none comes from memory, and the list does not hold every sandbox path.
_LEFT = r"(?<![\w.~}])"          # not after a letter, a digit, a dot, ~ or }: a longer path, a URL, ./x, ~/x, {base}/x
_RIGHT = r"(?![\w-]|\.\w)"       # the name ends here: "/home/claude." closing a sentence is it, "/home/claude.bak" is not
_FORBIDDEN_PATHS = (
    ("the versioned plugin cache folder",
     re.compile(r"(?i:plugins[\\/]+cache[\\/]+[^\\/\s\"']+[\\/]+econometrics)[\\/]+\d[\w.]*")),
    ("a Claude sandbox path",
     re.compile(_LEFT + r"/mnt/(?:user-data|skills|project|attach)" + _RIGHT
                + "|" + _LEFT + r"/home/claude" + _RIGHT
                + "|" + _LEFT + r"/root/\.claude" + _RIGHT
                + "|" + _LEFT + r"/tmp/claude(?:-\d+)?" + _RIGHT
                + r"|(?i:AppData[\\/]+Local[\\/]+Temp[\\/]+claude)(?=[\\/])")),
)
_FORBIDDEN_LISTED = ("/mnt/user-data, /mnt/skills, /mnt/project, /mnt/attach, /home/claude, /root/.claude, "
                     "/tmp/claude[-N], AppData\\Local\\Temp\\claude\\, "
                     "plugins/cache/<marketplace>/econometrics/<version>")


def _line_at(text, pos: int) -> int:
    """Line (from 1) of position `pos` of a source text or of its bytes, with the three line ends Python accepts in a
    source file: LF, CRLF and CR alone."""
    lf, cr, crlf = ("\n", "\r", "\r\n") if isinstance(text, str) else (b"\n", b"\r", b"\r\n")
    return text.count(lf, 0, pos) + text.count(cr, 0, pos) - text.count(crlf, 0, pos) + 1


_FIX_BYTES = ("save the script as UTF-8 without that byte, with no encoding declaration that says otherwise, and "
              "check it again")
_FIX_CODE = "correct the script so that it compiles, run it, and check it again"


def _utf8_or(enc) -> str:
    """"utf-8" for no declaration, a BOM or any spelling of UTF-8 (utf8, U8, cp65001); otherwise the declared name."""
    try:
        return "utf-8" if enc is None or codecs.lookup(enc).name in ("utf-8", "utf-8-sig") else enc
    except LookupError:
        return enc


def _declared(raw: bytes) -> str:
    """The encoding a source file declares in its first two lines, as written there ("" when it declares none)."""
    m = re.search(rb"coding[:=][ \t]*([-\w.]+)", b"\n".join(re.split(rb"\r\n|\r|\n", raw, maxsplit=2)[:2]))
    return m.group(1).decode("ascii", "replace") if m else ""


def _short(text, n: int = 240) -> str:
    """A text no longer than n characters: its head and its tail around "..." when it is longer."""
    text = str(text)
    return text if len(text) <= n else text[:n // 2] + "..." + text[-(n // 3):]


def _script_source(path: Path):
    """(text, syntax tree or None, why there is no tree, what to do about it) of a .py file.

    A null byte is looked for first. Then the text is decoded strictly in the encoding the file declares (UTF-8 with
    no declaration; a BOM means UTF-8). A null byte, or a byte outside the encoding, is reported as that, with its
    line, and the file is not parsed; nothing is said then about whether it compiles, because that depends on the
    Python version (3.14 refuses to run a file with a byte outside its encoding; 3.10 to 3.13 run it when the byte
    is in a comment and the file has a BOM or declares utf-8; 3.10 runs a file with a null byte). Otherwise the text
    is compiled, never run, and then parsed. Compiling is the interpreter's own answer, but for code within a few
    levels of the compiler's nesting limit (this function is called from deeper than a script is) and for a declared
    encoding that is not ASCII compatible (cp037), which the interpreter reads in another way. The text is returned
    either way, so that a path can still be searched."""
    raw = path.read_bytes()
    loose = raw.decode("utf-8", errors="replace")
    py = f"Python {sys.version_info[0]}.{sys.version_info[1]}"
    if b"\x00" in raw:                        # before the declaration is read: Python 3.14 stops there with other words
        return loose, None, f"has a null byte on line {_line_at(raw, raw.index(0))}", _FIX_BYTES
    enc, named = None, _declared(raw)
    try:      # the declaration is looked for in the first two lines, with any of the three line ends
        enc = tokenize.detect_encoding(io.BytesIO(raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).readline)[0]
        text = raw.decode(enc)
    except SyntaxError as e:
        if not (e.msg or "").startswith(("unknown encoding", "encoding problem")):      # not about the declaration:
            try:  # detect_encoding stopped at a byte that is not UTF-8 in those two lines: say the byte, as below
                raw.decode("utf-8-sig")
            except UnicodeDecodeError as e2:
                return (loose, None, f"has a byte that is not valid utf-8 on line {_line_at(e2.object, e2.start)}",
                        _FIX_BYTES)
        return loose, None, f"does not compile under {py} (SyntaxError: {e.msg})", _FIX_CODE
    except UnicodeDecodeError as e:           # e.object is what was decoded: with a BOM, the bytes after it
        return (loose, None, f"has a byte that is not valid {_utf8_or(enc)} on line {_line_at(e.object, e.start)}",
                _FIX_BYTES)
    except (LookupError, UnicodeError) as e:  # a declared codec that is not for text (rot13, hex) or decodes nothing
        return (loose, None, f"does not compile under {py} (it declares the encoding {named or '?'}, which "
                + ("is not a text encoding)" if isinstance(e, LookupError) else "could not decode it)"), _FIX_CODE)
    with warnings.catch_warnings():           # a SyntaxWarning of the script (an invalid escape) is not a finding here
        warnings.simplefilter("ignore")
        try:
            compile(text, str(path), "exec", dont_inherit=True)       # the text, as the interpreter does; nothing runs
        except SyntaxError as e:              # IndentationError and TabError are SyntaxErrors: the class is named
            return (text, None, f"does not compile under {py} ({type(e).__name__}: {e.msg}"
                    + (f", line {e.lineno}" if e.lineno else "") + ")", _FIX_CODE)
        except RecursionError:
            return (text, None, f"does not compile under {py} (RecursionError: the code is nested deeper than the "
                    "compiler goes)", _FIX_CODE)
        except MemoryError:
            return text, None, f"does not compile under {py} (MemoryError: the compiler ran out of memory on it)", _FIX_CODE
        except ValueError as e:               # a lone surrogate in the decoded text (a declared unicode_escape, utf-7)
            return text, None, f"does not compile under {py} ({type(e).__name__}: {_short(str(e), 160)})", _FIX_CODE
        try:
            return text, ast.parse(text, filename=str(path)), None, None
        except (RecursionError, MemoryError, SyntaxError, ValueError) as e:      # it compiled, yet no tree here
            return (text, None, f"compiles under {py}, but its syntax tree could not be built here ({type(e).__name__})",
                    "read the script for the call to run_manifest, which this check could not do")


def _calls_to(tree, name: str) -> int:
    """Calls the syntax tree shows under `name`: X.name(...) on any object, or n(...) when n was imported as `name`
    (from any module, also under another name; `from reporting import *` too) or bound to X.name by one assignment.
    A comment or a string is not a call. Whose function it is cannot be told, and a call made in another way
    (getattr, functools.partial, a name bound by unpacking or from another name) is not seen."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == name:                                         # from any module: a helper may re-export it
                    bound.add(a.asname or a.name)
                elif a.name == "*" and (node.module or "").split(".")[-1] == "reporting":
                    bound.add(name)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute) and node.value.attr == name:
            bound.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Call)
               and ((isinstance(node.func, ast.Attribute) and node.func.attr == name)
                    or (isinstance(node.func, ast.Name) and node.func.id in bound)))


def _imported_modules(tree) -> set:
    """The dotted names, as tuples, of what the code's import statements name: for `import a.b`, (a,) and (a, b); for
    `from a.b import x`, those and (a, b, x), which is the module x of the package a.b when x is one; for a relative
    import, the same without the dots in front (`from . import m` gives (m,))."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = tuple(a.name.split("."))
                names.update(parts[:k] for k in range(1, len(parts) + 1))
        elif isinstance(node, ast.ImportFrom):
            parts = tuple(node.module.split(".")) if node.module else ()
            names.update(parts[:k] for k in range(1, len(parts) + 1))
            names.update(parts + (a.name,) for a in node.names)
    return names


def _is_imported(script: Path, imports: set) -> bool:
    """Is the script the module one of these dotted names means? `m` is m.py in any folder (which folders the
    interpreter would search is not known here); `a.m` is m.py in a folder named a, so `import scipy.stats` is not a
    delivered stats.py; a package's __init__.py goes by its folder. Names are compared as written, case included."""
    q = Path(os.path.abspath(script))
    module = q.parent.parts + (() if q.stem == "__init__" else (q.stem,))
    return any(module[-len(parts):] == parts for parts in imports)


def deliverable_check(scripts, show: bool = True) -> dict:
    """Read the script(s) of one delivery, without running them, for two rules that can be read from a file with no
    judgment (v2.12.26). (1) None of the listed paths anywhere in the text, comments included: the sandbox paths
    /mnt/user-data, /mnt/skills, /mnt/project, /mnt/attach, /home/claude, /root/.claude and /tmp/claude[-N], the
    Claude Code scratchpad AppData\\Local\\Temp\\claude\\, and the versioned plugin-cache folder
    plugins/cache/<marketplace>/econometrics/<version>. It is a list, not every sandbox path. (2) A call to
    `run_manifest` in each script, except a script that another script of the same call imports (a module).
    `scripts` is one path or the list of the scripts of one delivery.
    show=False does not silence a finding (v2.12.27): the call prints one line with the code of each finding, and in full
    each finding whose message and action it had not printed yet, up to 5 of a code in a process; the rest is in `warnings`.

    Returns a dict (v2.12.26: keys exact):
      "passed"    bool, True when none of the three findings below was produced; it covers nothing else
      "scripts"   list of dicts with keys ["script", "parsed", "forbidden_paths", "run_manifest_calls",
                  "imported_by"], one per script: "forbidden_paths" a list of dicts with keys ["line", "kind",
                  "text"]; "run_manifest_calls" a count, None when the script was not parsed; "imported_by" the
                  names of the scripts of the call that import it, None when a script of the call was not parsed
                  (the call is then asked of no script)
      "used"      dict, keys ["scripts", "python", "skill_version"]
      "warnings"  list of dicts with keys ["level", "message", "action", "code"], level "warning"; the codes are
                  "forbidden_path", "no_run_manifest" (one finding per script) and "script_not_parsed"

    The rules. (1) is for every delivered script (SKILL.md, section 4, "Deliver code"). (2) is written for a script
    that produces numbers for a report (section 4; references/interpretation-rules.md, "Deliverables carry a run
    manifest"). The function cannot tell which script that is: it gives the finding for any script of the call
    without the call, a teaching example included. A script that another one imports is taken for a module and is
    not asked for the call: also when it prints numbers of its own, when the import is written where it never runs,
    and when the name is that of a module the other script finds elsewhere (a delivered inference.py beside `import
    inference`, which Python finds in the skill). Scripts that import each other in a circle pass with no call in
    any.

    What it does not read: the study card (run_manifest reports a card that is missing or was changed, when the
    script passes study_card=), the numbers, the warnings, the answer, and where in the script the call is or what
    its arguments are (`reporting.run_manifest()` as the first statement counts). A path joined at run time
    (os.path.join, a piece interpolated in an f-string) is not text and is not seen; a real folder of a listed name
    on the user's machine (a user named claude, a mount at /mnt/project) is taken for the sandbox. A call is
    X.run_manifest(...) on any object, or n(...) when n was imported as run_manifest or bound to X.run_manifest by
    one assignment: whose function it is cannot be told, and a call inside a function that is never called, or
    under a condition that never holds, counts. A call made in another way is not seen (getattr,
    functools.partial, a name bound by unpacking, by an annotated assignment or from another name, a function of
    a module the script imports that makes the call), and the finding is then a false alarm. An import is read by
    its dotted name: `import m` and `from m import x` name the script m.py of the call, in any folder (which folders
    the interpreter would search is not known here); `import p.m` and `from p import m` name m.py in a folder p, and
    the __init__.py of that folder, so `import scipy.stats` does not make a delivered stats.py a module. Names are
    compared as written: the case counts and a link is not followed. importlib.import_module("m") and
    __import__("m") are not seen, so "no import of it was found" says what was read, not that there is none. Two
    scripts of one file name are named by the path as given. A script that was not parsed (it does not compile, or
    it has a byte outside its declared encoding or a null byte) is "script_not_parsed", and the call is then asked
    of no script of the call. A folder is refused: the function does not guess which of its files are the
    delivery. What was measured, and on which scripts, is in references/interpretation-rules.md (v2.12.26).

    show (v2.12.27): True prints the lines of the check and each finding. With show=False the lines of the check are not
    printed and a finding is still not silent: the call prints one line, `deliverable_check (show=False): N finding(s):
    <codes>`, and under it, in full (level, message, action, code), each finding whose text (message and action) this
    function had not yet printed in full with show=False in the process, up to 5 different texts of one code. In the
    line, a finding whose text was already printed is marked with its level and "same text in full earlier in this
    process" (the same words: the mark does not tell two files of one name apart), and one past the 5 with its level and
    "not in full"; the line then ends by saying that such a finding is in the returned `warnings` and that a call with
    show=True prints it, as it prints every finding every time. Every finding is in `warnings` either way, and a call
    with no finding prints nothing. A process started by fork starts its own count. Until v2.12.26 show=False printed
    nothing.
    A script whose file name the output cannot encode (a byte that is not UTF-8 in the name) is printed with that
    byte as an escape, where the call raised UnicodeEncodeError before v2.12.27; the result keeps the path as given."""
    if isinstance(scripts, (str, os.PathLike)):
        scripts = [scripts]
    try:
        paths = [Path(x) for x in scripts]
    except TypeError:
        raise ValueError("scripts must be the path of a .py file or a list of such paths") from None
    if not paths:
        raise ValueError("scripts is empty: name the script(s) of the delivery")
    sources = []
    for q in paths:
        try:
            if q.is_dir():
                raise ValueError(f"{_short(q)} is a folder: name the script(s) of the delivery (a folder may hold "
                                 "other scripts, and this function does not guess which ones are delivered)")
            if q.suffix.lower() != ".py":
                raise ValueError(f"{_short(q.name)}: deliverable_check reads .py scripts only")
            if not q.is_file():
                raise ValueError(f"{_short(q)} not found")
            sources.append(_script_source(q))
        except OSError as e:                  # no permission to read it, a name the system refuses
            raise ValueError(f"{_short(q.name, 120)} could not be read "
                             f"({type(e).__name__}: {e.strerror or e})") from None
    names = [q.name for q in paths]           # two scripts of one file name are told apart by the path as given
    names = [n if names.count(n) == 1 else _short(q) for n, q in zip(names, paths)]
    rows, warns = [], []
    for q, name, (text, tree, why, fix) in zip(paths, names, sources):
        hits = [{"line": _line_at(text, m.start()), "kind": kind, "text": m.group(0)}
                for kind, rx in _FORBIDDEN_PATHS for m in rx.finditer(text)]
        hits.sort(key=lambda h: h["line"])
        rows.append({"script": str(q), "parsed": tree is not None, "forbidden_paths": hits,
                     "run_manifest_calls": None if tree is None else _calls_to(tree, "run_manifest"),
                     "imported_by": None})
        if hits:
            shown = "; ".join(f"line {h['line']}, {h['kind']} ({h['text']})" for h in hits[:5])
            more = f"; and {len(hits) - 5} more" if len(hits) > 5 else ""
            warns.append(_finding(
                "warning", f"{name} names a path that a delivered script must not carry: {shown}{more}",
                "take it out of the script, comments included (SKILL.md, section 4, \"Deliver code\"): a data or "
                "output file is named by a path that exists where the user runs the script, and the skill is found "
                "by the locator block of references/interpretation-rules.md (\"Script skeleton\"); in your own "
                "environment ECONOMETRICS_SKILL_DIR names the skill folder. Then check the script again",
                code="forbidden_path"))
        if tree is None:
            warns.append(_finding("warning", f"{name} {why}, so its calls were not read, and the call to run_manifest was "
                                  "asked of no script of this call", fix, code="script_not_parsed"))
    asked = all(r["parsed"] for r in rows)    # with a script not parsed its imports are unknown: the call is not asked
    if asked:
        imports = [_imported_modules(tree) for _, tree, _, _ in sources]
        files = [os.path.abspath(q) for q in paths]
        for k, (q, name, r) in enumerate(zip(paths, names, rows)):
            r["imported_by"] = [names[j] for j in range(len(paths))      # by another file: not by itself, and not by
                                if files[j] != files[k] and _is_imported(q, imports[j])]      # the same file given twice
            if not r["run_manifest_calls"] and not r["imported_by"]:
                warns.append(_finding(
                    "warning", f"no call to run_manifest was found in {name}"
                    + (", and no import of it was found in the other scripts of this call" if len(paths) > 1 else ""),
                    "if the script produces numbers for a report, end it with reporting.run_manifest, with the data "
                    "file in files= (or simulated=True) and the study card in study_card= (SKILL.md, section 4); a "
                    "module that only holds functions needs none when the script that imports it is in the same "
                    "call", code="no_run_manifest"))
    out = {"passed": not warns, "scripts": rows,
           "used": {"scripts": [str(q) for q in paths], "python": sys.version.split()[0], "skill_version": SKILL_VERSION},
           "warnings": warns}
    if show:
        _out(f"\nDeliverable check (skill {SKILL_VERSION}): {len(rows)} script(s) read, none run")
        _out(f"  paths looked for: {_FORBIDDEN_LISTED}")
        for name, r in zip(names, rows):
            n = r["run_manifest_calls"]
            _out(f"  {name}: "
                 + (f"a listed path in {len(r['forbidden_paths'])} place(s)" if r["forbidden_paths"]
                    else "none of the listed paths")
                 + ("; not parsed" if n is None else f"; {n} call(s) to run_manifest")
                 + (f"; imported by {', '.join(r['imported_by'])}" + ("" if n else ", so not asked for the call")
                    if r["imported_by"] else ""))
        _out("  " + ("PASSED" if out["passed"] else f"FAILED: {len(warns)} finding(s)")
             + (" on the two items read (the listed paths; a call to run_manifest in each script that no other "
                "imports)." if asked else " on the listed paths; the call to run_manifest was asked of no script, "
                "because one was not parsed.")
             + " Not read: the study card, the numbers, the answer")
    _report_findings("deliverable_check", warns, show)
    return out


def cross_check(estimates, se: float | None = None, tol_se: float = 1.0, rel_tol: float = 1e-6,
                label: str = "estimate", weak_ratio: float = 0.25, alpha: float = 0.05, show: bool = True) -> dict:
    """Independent verification of a headline number (the dynare-mcp idea of solving the same
    model twice): pass the same quantity computed by different routes, e.g. {"DR": ..., "outcome
    regression": ..., "IPW": ...}, {"statsmodels": ..., "linearmodels": ...} or {"formula": ...,
    "simulation": ...}. With se, routes that estimate the same target under different modelling
    assumptions agree if they are within tol_se standard errors; without se, they must agree to
    rel_tol (two implementations of the same estimator). Disagreement is a finding: report it,
    do not pick the most convenient number.
    show=False does not silence a finding (v2.12.27): the call prints one line with the code of each finding, and in full
    each finding whose message and action it had not printed yet, up to 5 of a code in a process; the rest is in `warnings`.

    Returns a dict (v2.7.2: keys exact, the same with one route):
      "table"          DataFrame, one row per route, one column named by label (default: columns ["estimate"])
      "spread"         float, max minus min of the estimates (NaN with one route)
      "spread_pair"    tuple (route with the smallest estimate, route with the largest, the first in order on a tie),
                       None with one route or a spread of zero (v2.12.30)
      "to_first"       Series, each route minus the first route (after routes with no number are dropped), None
                       with one route (v2.12.30)
      "agree"          bool, or None when nothing was checked
      "criterion"      str, the rule used ("within 1 SE (0.2)", "not checked", ...)
      "null"           bool, the routes agree and every one is compatible with zero
      "kind"           str: "method" (with a positive se) or "implementation" (without), or None
      "weak"           bool, the tolerance is a large share of the estimate
      "note"           str ("" when there is nothing to add)
      "warnings"       list of findings, each {"level", "message", "action"} (since v2.12.17; a list of str before),
                       and "code" since v2.12.27: "routes_not_checked" (fewer than two routes), "routes_disagree",
                       "agreement_uninformative" or "check_weak"

    estimates: a dict or a pandas Series of numbers, e.g. att_gt's res["cross_check"] passed as
    it is (a Series dr/reg/ipw). At least two routes are needed: with one, nothing was checked,
    and the result says so instead of reporting agreement. Pass the headline number first: with three
    or more routes the printed line and a disagreement name the two routes that make the spread and the
    distance of each route to the first (v2.12.30), so a spread made by two checks of each other is not
    read as a distance from the headline number. When the first route has no number, the line says so and
    names the route the distances are measured from.

    What was checked (v2.3.7, result["kind"]): with se, routes are different methods or assumptions
    (kind "method"), an independent check of the result. Without se they must agree to rel_tol, which
    only two implementations of the same estimator do (kind "implementation"): that verifies the
    arithmetic, not the method, and is printed as an implementation check, never as an independent
    confirmation. For a headline number, add a route with a different method (robust vs OLS,
    bootstrap vs analytic CI, DR vs outcome regression vs IPW, formula vs simulation).

    A tolerance can be too loose to test anything (v2.4.6.1): when tol_se·se exceeds weak_ratio (25%) of the
    estimate's size, "agree" would have been printed for routes far apart in practical terms (in a 12-month
    inflation forecast of 5.3% with SE 2.1, anything from 3.2% to 7.4% "agreed"). The result then says the check
    is weak and reports the actual spread, which is the number to judge. When every route is compatible with
    zero at level alpha (|estimate| < z·SE, z = Φ⁻¹(1 − alpha/2); 1.96 for the default 0.05; v2.4.7.1, alpha since
    v2.4.7.2), the agreement is flagged as uninformative: two estimates compatible with zero agree with each
    other trivially.

    Not independent routes (v2.12.8): estimators that share simulation draws (the same shocks or the same bootstrap
    draws), such as estimation.emm and estimation.indirect_inference run on the same simulator and the same shocks,
    or two bootstraps with the same draws; their agreement does not confirm a number. Simulate again with other shocks,
    or add a route with a different method.

    show (v2.12.27): True prints the line of the check and each finding. With show=False the line of the check is not
    printed and a finding is still not silent: the call prints one line, `cross_check (show=False): N finding(s):
    <codes>`, and under it, in full (level, message, action, code), each finding whose text (message and action) this
    function had not yet printed in full with show=False in the process, up to 5 different texts of one code. In the
    line, a finding whose text was already printed is marked with its level and "same text in full earlier in this
    process" (the same words: the mark does not tell two files of one name apart), and one past the 5 with its level and
    "not in full"; the line then ends by saying that such a finding is in the returned `warnings` and that a call with
    show=True prints it, as it prints every finding every time. Every finding is in `warnings` either way, and a call
    with no finding prints nothing. A process started by fork starts its own count. Until v2.12.26 show=False printed
    nothing."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if isinstance(estimates, dict) and any(isinstance(v, dict) for v in estimates.values()):
        estimates = {k: (v.get("estimate") if isinstance(v, dict) else v) for k, v in estimates.items()}
    s_all = pd.Series(estimates, dtype=float)
    s = s_all.dropna()
    if len(s) < 2:
        msg = _finding("warning", f"cross_check received {len(s)} route(s) for the {label}: nothing was verified",
                       "pass at least two independent computations (for att_gt: "
                       "reporting.cross_check(res['cross_check'], se=...)) and do not report an agreement",
                       code="routes_not_checked")
        if show:
            _out()
        _report_findings("cross_check", [msg], show)
        return {"table": s.rename(label).to_frame(), "spread": np.nan, "spread_pair": None, "to_first": None,
                "agree": None, "criterion": "not checked", "kind": None, "weak": False, "null": False, "note": "",
                "warnings": [msg]}
    spread = float(s.max() - s.min())
    pair = (str(s.idxmin()), str(s.idxmax())) if spread > 0 else None
    to_first = s - s.iloc[0]
    if se is not None and np.isfinite(se) and se > 0:
        kind = "method"
        agree = spread <= tol_se * se
        crit = f"within {tol_se:g} SE ({se:.4g})"
    else:
        kind = "implementation"
        scale = max(1.0, float(s.abs().max()))
        agree = spread <= rel_tol * scale
        crit = f"to a relative tolerance of {rel_tol:g}"
    where = ""
    if len(s) >= 3:
        def _dist(v):
            return f"{v:+.4g}" + (f" ({v / se:+.2f} SE)" if kind == "method" else "")
        first = (f"the first route ({s_all.index[0]}) has no number; distance to the first route with one ({s.index[0]})"
                 if len(s_all) and s_all.index[0] != s.index[0] else f"distance to the first route ({s.index[0]})")
        where = ((f"; the spread is between {pair[0]} and {pair[1]}" if pair else "; the routes are equal")
                 + f"; {first}: " + ", ".join(f"{k} {_dist(v)}" for k, v in to_first.iloc[1:].items()))
    warns = [] if agree else [_finding(
        "warning", f"Independent routes disagree on the {label}: " + ", ".join(f"{k} {v:.6g}" for k, v in s.items())
        + f" (spread {spread:.4g}, required {crit}{where})",
        "report every route and the spread, find the assumption that separates them, and do not pick the most "
        "convenient number" if kind == "method" else
        "the same estimator computed twice should agree to numerical precision: look for a coding or data "
        "difference between the two computations before reporting either number", code="routes_disagree")]
    weak = False
    null = False
    size = float(s.abs().mean())
    # every route compatible with zero at alpha (|estimate| < z SE): agreeing then says nothing about the effect
    from scipy import stats
    z = float(stats.norm.ppf(1 - alpha / 2))
    if kind == "method" and agree and float(s.abs().max()) < z * se:
        null = True
        warns.append(_finding(
            "warning", f"uninformative agreement: every route is compatible with zero at alpha = {alpha:g} "
                       f"(|{label}| < {z:.3g} SE = {z * se:.4g}); the routes agree, but the effect itself is not measured",
            "do not report the agreement as a confirmation of the effect; report the interval and the effect the "
            "test could have detected", code="agreement_uninformative"))
    # weak only for an agreement on an estimate clearly away from zero: for a statistically null estimate
    # (|estimate| below the tolerance) the relative size of the tolerance means nothing
    if kind == "method" and agree and not null and size > tol_se * se and tol_se * se > weak_ratio * size:
        weak = True
        warns.append(_finding(
            "warning", f"weak check: the tolerance ({tol_se:g} SE = {tol_se * se:.4g}) is {tol_se * se / size:.0%} of "
                       f"the {label}, so routes far apart in practice would still 'agree'",
            f"judge the spread ({spread:.4g}) against the difference that matters for the decision, and report the "
            "spread, not the agreement", code="check_weak"))
    note = ("" if kind == "method" else
            "same estimator computed twice: this verifies the arithmetic, not the method, and is not an independent "
            "confirmation; for a headline number add a route with a different method (pass se=).")
    out = {"table": s.rename(label).to_frame(), "spread": spread, "spread_pair": pair, "to_first": to_first.rename(label),
           "agree": bool(agree), "criterion": crit, "null": null, "kind": kind, "weak": weak, "note": note,
           "warnings": warns}
    if show:
        head = "Independent check (different methods)" if kind == "method" else "Implementation check"
        _out(f"\n{head} of the {label}: " + ", ".join(f"{k} {v:.6g}" for k, v in s.items())
             + f" → {'agree' if agree else 'DISAGREE'} ({crit}; spread {spread:.4g})")
        if where:
            _out("  " + where[2:])
        if note:
            _out("  note: " + note)
    _report_findings("cross_check", warns, show)
    return out
