"""Documented changes to econometrics/SKILL.md (and, since v2.8.2, econometrics/statistics/SKILL.md), release by
release, as (now, then) pairs. A test that pins the hash of an
earlier SKILL.md undoes exactly these pairs (each must occur once) and compares, so it keeps proving that nothing
else changed (lesson of v2.5.1: never re-pin a hash). Not part of the package.
"""

ROW_GMM = ("| Moment conditions (an Euler equation, a structural equation with instruments): GMM (a linear IV "
           "equation: `diagnostics.iv_report`, row \"Panel data, endogeneity, instruments\"; a dynamic panel: "
           "`systems.dynamic_panel`), Hansen's J, a rank test of whether the moments can identify the parameters; a "
           "likelihood ratio between nested fits with restrictions of any form | `estimation-theory.md` §7–8 | "
           "`estimation.gmm`, `lr_test` |\n")
ROW_SEQ = ("| Data arriving one at a time (an A/B test, quality control, a trial): Wald's sequential test of a simple "
           "against a simple hypothesis, which stops early; the error of peeking at a fixed-sample test and the "
           "per-look level that keeps it; sample size from divergences | `statistics-foundations.md` §14 | "
           "`sequential.sprt_design`, `sprt`, `peeking_size`, `n_for_error`, `divergence` |\n")
CARD_KEYS = (" Its keys are exact: `question`, `estimand`, `design`, `assumption`, `y`, `treatment`, `X`, `W`, `Z`, "
             "`data`, `threats`, `robustness_plan`, `alpha`, `family_of_tests` (the family of section 4), `mde` "
             "(forecasts: `horizon`, `loss`, `benchmarks`, `window`).")
EST_GMM = ("; generic GMM from user-written moments (one-step, two-step, iterated; robust or HAC weight; Hansen's J with "
           "its right-tail p-value; a rank test of identification), likelihood ratio between nested `mle` fits (with the "
           "50:50 boundary mixture for one restriction)")
ROW_SEQ_SCRIPT = ("| `sequential.py` | Wald's SPRT (design with simulated errors and sample sizes, and a run on data in "
                  "arrival order), the type I error of peeking at a fixed-sample test and the Pocock per-look level, KL, "
                  "Jensen-Shannon, Chernoff and Bhattacharyya divergences, KL rates between Markov chains or VAR(1) "
                  "models, sample size of the likelihood-ratio test for target errors, small error probabilities by "
                  "importance sampling |\n")

# v2.8.1 (CHANGELOG v2.8.1): description, two rows in §2, the card keys in §3, estimation.py and sequential.py in §6.
V281 = (
    ("power and sample size, A/B peeking and SPRT, any regression (OLS, IV, panel, logit/probit), GMM, effect of X on Y,",
     "power and sample size, any regression (OLS, IV, panel, logit/probit), effect of X on Y,"),
    ("`wild_cluster_bootstrap` |\n" + ROW_GMM + ROW_SEQ, "`wild_cluster_bootstrap` |\n"),
    ("and a reason." + CARD_KEYS, "and a reason."),
    ("wild cluster bootstrap-t with CI" + EST_GMM + " |\n" + ROW_SEQ_SCRIPT, "wild cluster bootstrap-t with CI |\n"),
)


def undo(text: str, pairs) -> tuple[str, list]:
    """Undo each (now, then) pair once. Returns the text and the pairs that did not occur exactly once."""
    bad = [now for now, _ in pairs if text.count(now) != 1]
    for now, then in pairs:
        text = text.replace(now, then, 1)
    return text, bad


# v2.8.2 (CHANGELOG v2.8.2): statistics/SKILL.md, item 2 names sequential.py and §14. The main SKILL.md is unchanged.
STAT_SEQ = (" For an A/B test or other data looked at as they arrive (daily looks, stopping at the first p < 0.05, a "
            "sequential design), read §14 of the same file and use `../scripts/sequential.py` (peeking_size, "
            "sprt_design, sprt, n_for_error).")
STAT_V282 = (
    ("the Module 0 demos in `../scripts/simulation.py`." + STAT_SEQ + "\n",
     "the Module 0 demos in `../scripts/simulation.py`.\n"),
)

# v2.9.0 (CHANGELOG v2.9.0): the routing row and the script row of state_space name the general state-space functions.
V290 = (
    ("| Time-varying relations, regimes, pairs; the underlying level or trend of a noisy series, measurement error, "
     "missing values (state space, Kalman filter) | `state-space-regimes.md` | `state_space.*` "
     "(`unobserved_components`, `kalman_filter`), `regimes.*` |",
     "| Time-varying relations, regimes, pairs | `state-space-regimes.md` | `state_space.*`, `regimes.*` |"),
    ("| `state_space.py`, `regimes.py` | Kalman time-varying coefficients, half-life, pairs; local level/trend with "
     "measurement error and missing data, Kalman filter, smoother and steady state of a given system (implied VAR); "
     "Markov switching, HMM, K-means regimes |",
     "| `state_space.py`, `regimes.py` | Kalman time-varying coefficients, half-life, pairs; Markov switching, HMM, "
     "K-means regimes |"),
)

# v2.10.0 (CHANGELOG v2.10.0): the DiD routing row names the sensitivity to parallel trends and a script row for
# did_sensitivity.py. The description and section 4 are unchanged.
V2100 = (
    ("| Any DiD: which design and estimator (binary or dose, reversals, staggered dates); second route to `att_gt`; "
     "someone's TWFE; how large a violation of parallel trends would overturn the result (a pre-trend test that does "
     "not reject proves nothing) | `causal-inference.md` §6, §6.3 | `causal.did_design` (first), `did_imputation`, "
     "`did_compare`, `twfe_weights`, `did_sensitivity.honest_did_from` |",
     "| Any DiD: which design and estimator (binary or dose, reversals, staggered dates); second route to `att_gt`; "
     "someone's TWFE | `causal-inference.md` §6 | `causal.did_design` (first), `did_imputation`, `did_compare`, "
     "`twfe_weights` |"),
    ("| `did_sensitivity.py` | Sensitivity of an event study to violations of parallel trends (Rambachan-Roth): robust "
     "CIs under relative-magnitude and smoothness restrictions, the breakdown value, from `att_gt` with a universal "
     "base or a TWFE event study |\n| `dag.py` |", "| `dag.py` |"),
)

# v2.11.0 (CHANGELOG v2.11.0): a routing row for Bayesian updating (after the sequential row, which must stay right
# after the GMM row: test_v281) and a script row for bayes.py; the description is
# unchanged (1017 of 1024 characters). statistics/SKILL.md: the description and item 2 name bayes.py and section 15.
ROW_BAYES = ("| A probability or a mean updated with a prior: posterior, credible interval, the probability of exceeding a "
             "threshold, prior sensitivity; credible vs confidence intervals | `statistics-foundations.md` §15 | "
             "`bayes.beta_binomial`, `normal_mean` |\n")
ROW_BAYES_SCRIPT = ("| `bayes.py` | Conjugate Bayesian updating: Beta-binomial (a probability) and a normal mean with known "
                    "sigma or a normal-inverse-gamma prior; credible interval, P(parameter > c), predictive, prior "
                    "sensitivity table, the confidence interval side by side |\n")
V2110 = (
    (ROW_BAYES + "| Groups/experiments, outliers", "| Groups/experiments, outliers"),
    (ROW_BAYES_SCRIPT + "| `sequential.py` |", "| `sequential.py` |"),
)
STAT_V2110 = (
    ("whether a 'not significant' result means no effect, updating a probability or a mean with a prior (Bayesian, "
     "credible interval), or teaching basic statistics.",
     "whether a 'not significant' result means no effect, or teaching basic statistics."),
    ("For a probability or a mean updated with a prior (posterior, credible interval, P(theta > c)), read §15 and use "
     "`../scripts/bayes.py` (beta_binomial, normal_mean). For an A/B test", "For an A/B test"),
)

# v2.11.2 (CHANGELOG v2.11.2): statistics/SKILL.md, a paragraph before the list says that every number comes from the
# skill's functions, with a one-line command for a quick number, and the intro says "adds no methods" (it no longer
# holds no instructions). The description and the numbered items are unchanged; the main SKILL.md is unchanged.
STAT_RULE = '**Every number comes from the skill\'s functions, even in a one-line answer.** Do not compute it with statsmodels, scipy or a hand formula: the skill\'s functions carry the edge cases and warnings the main skill\'s rules are written for (statsmodels\' Wilson upper limit for 12 successes in 12 is 0.9999999999999999, the skill\'s is 1; a Wald interval collapses to a point there in any library). For a quick number, run the function right away, with the folder named on the "Base directory for this skill" line above as the last argument and the counts in place of `<k>` and `<n>` (`python3` instead of `py` on macOS and Linux; if neither starts, follow the environment section of the main skill), and still do the steps below:\n\n```\npy -c "import sys; sys.path.insert(0, sys.argv[1] + \'/../scripts\'); import inference; inference.proportion_ci(<k>, <n>)" "<base directory>"\n```\n\nThis command is for the computation in this session only: a script you deliver starts with the main skill\'s locator block, never with this path.\n'
STAT_V2112 = (
    ("It adds no methods of its own, so that every number still comes from the same tested scripts and rules.\n\n"
     + STAT_RULE,
     "It holds no instructions of its own, so that every number still comes from the same tested scripts and rules.\n"),
)

# v2.12.0 (CHANGELOG v2.12.0): a routing row for estimation by simulation (after the Bayes row) and the text of
# estimation.py in section 6; the description is unchanged (1017 of 1024 characters); section 4 is unchanged.
ROW_SIM = '| A model that can be simulated but has no likelihood to write (stochastic volatility, latent states, a structural model solved numerically; a linear Gaussian state space and a GARCH have a likelihood and go to their own rows): match the score of an auxiliary model (efficient method of moments) or chosen statistics or moments (indirect inference, simulated method of moments); never simulated moments through `estimation.gmm` | `estimation-theory.md` §9 | `estimation.emm`, `indirect_inference` |\n'
EST_SIM = '; estimation by simulation for models without a likelihood: `emm` (score of an auxiliary model, Gallant-Tauchen) and `indirect_inference` (statistics or moments), with the simulation factor, J and identification checks'
V2120 = (
    (ROW_SIM + "| Groups/experiments, outliers", "| Groups/experiments, outliers"),
    ("(with the 50:50 boundary mixture for one restriction)" + EST_SIM + " |",
     "(with the 50:50 boundary mixture for one restriction) |"),
)

# v2.12.9 (CHANGELOG v2.12.9): section 4 gains the rule "The recommended model is a fitted model" after "No invented
# numbers" (the rule of v2.12.2 in interpretation-rules.md, made general); the description and the rest are unchanged.
R4_RULE = ("- **The recommended model is a fitted model.** A model or specification named as the recommendation is "
           "estimated in the script, and every number quoted for it (coefficients, persistence or half-life, information "
           "criteria, forecasts) is printed by that fit. A number from a neighbouring fit (another error distribution, "
           "lag order or set of controls, the model with or without a term) is not the recommended model's, however "
           "close: fit the recommended model, or say which fit each number comes from; if it cannot be fitted (it does "
           "not converge after the remedies above, or its output says not to report it), say so and recommend among the "
           "fitted models (`interpretation-rules.md`, v2.12.2 and v2.12.9).")
V2129 = (
    ("v2.6.8 and v2.6.10).\n" + R4_RULE + "\n\n## 5. Output contract", "v2.6.8 and v2.6.10).\n\n## 5. Output contract"),
)

# v2.12.17 (CHANGELOG v2.12.17): in section 4, "Relay every diagnostic verdict as printed" gains one sentence (every
# WARNING and NOTICE reaches the answer with its action; RESP-02 of the backlog); in section 6, the correlogram of
# ts_univariate is described with both bands (DOC-04). The description and the rest are unchanged.
RELAY_SENTENCE = (" Every WARNING and NOTICE the script prints reaches the answer, with its action when it has one; "
                  "identical warnings may be grouped, and one that does not apply to the question is still named, with "
                  "the reason (`interpretation-rules.md`, v2.12.17).")
V21217 = (
    ("a script whose output contradicts the text is a failed deliverable." + RELAY_SENTENCE,
     "a script whose output contradicts the text is a failed deliverable."),
    ("One series: correlogram with classical (Bartlett) and robust bands, a lag flagged outside both, and a BIC grid,",
     "One series: correlogram with Bartlett bands and a BIC grid,"),
)

# v2.12.25 (CHANGELOG v2.12.25): in section 4, the last clause of "Advice must match the tools" says where and how an
# answer declares code that is not the skill's (RESP-14 of the backlog; measured in sessions with each wording). The
# two duties of the old clause stay (write the code; say so). Nothing else changes.
OWN_CODE_OLD = "if no function exists, say so and write the code."
OWN_CODE_NEW = ("if the skill has no function for a step (a test, an interval, a bootstrap), write the code and say in "
                "the answer, where that step's result is given, that it is code written for this session and not a "
                "tested function of the skill.")
V21225 = (
    ("never recommend a step and show code that does something else; " + OWN_CODE_NEW,
     "never recommend a step and show code that does something else; " + OWN_CODE_OLD),
)

# v2.12.29 (CHANGELOG v2.12.29): one sentence at the end of "Deliver code, not only a plan" of section 4 tells the
# session to run the delivery gate of v2.12.26 and says of which scripts the manifest is asked (ENT-01 and ENT-02 of
# the backlog; measured in sessions with and without it). No sentence of the section left or changed.
GATE_ANCHOR = "Test the script on data that include the awkward cases (skipped events, missing values, repeated units)."
GATE_SENTENCE = (" After its last edit and before the answer, run `reporting.deliverable_check` on all the scripts of "
                 "the delivery in one call and fix each finding; the manifest is asked of every script whose numbers "
                 "answer a question about the user's data, a quick calculation included, and not of a teaching "
                 "example.")
V21229 = (
    (GATE_ANCHOR + GATE_SENTENCE, GATE_ANCHOR),
)

# Every documented change, per file (path under econometrics/) and version. A new release appends its pairs here and
# the tests that pin an older hash keep working through undo_since (v2.8.2, S3-8 of review r1 of v2.8.1).
CHANGES = {
    "SKILL.md": (("2.8.1", V281), ("2.9.0", V290), ("2.10.0", V2100), ("2.11.0", V2110), ("2.12.0", V2120),
                 ("2.12.9", V2129), ("2.12.17", V21217), ("2.12.25", V21225), ("2.12.29", V21229)),
    "statistics/SKILL.md": (("2.8.2", STAT_V282), ("2.11.0", STAT_V2110), ("2.11.2", STAT_V2112)),
}


def _vt(version: str) -> tuple:
    parts = str(version).split(".")
    if not parts or not all(p.isdigit() for p in parts):
        raise ValueError(f"not a release number: {version!r}")
    if len(parts) > 4:
        raise ValueError(f"not a release number: {version!r}")
    return tuple(int(p) for p in parts) + (0,) * (4 - len(parts))   # "2.8" == "2.8.0" (review r1 of v2.8.2, S3-6)


def undo_since(text: str, file: str, version: str) -> tuple[str, list]:
    """The text of `file` as it was at release `version`: undo, newest first, the pairs of every later release in
    CHANGES. Returns the text and the pairs that did not occur exactly once (each checked on the text as it is when
    its release is undone). KeyError for a file without a registry; ValueError for a malformed version."""
    base = _vt(version)
    bad = []
    for ver, pairs in sorted(CHANGES[file], key=lambda vp: _vt(vp[0]), reverse=True):
        if _vt(ver) > base:
            text, b = undo(text, pairs)
            bad += b
    return text, bad
