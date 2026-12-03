# Reviewer mode

Use when the user asks to review, audit or referee someone else's empirical work: a paper, a consulting report, an expert opinion, a model in a spreadsheet, a regression table in a deck. The output is a written opinion: what the work claims, whether the evidence supports it, and what would change the conclusion.

## 1. Output

1. **Summary of the claim** in two sentences: the estimand, the design, the headline number.
2. **Verdict**: supported / partially supported / not supported, with one sentence of why.
3. **Findings**, each with a severity:
   - **Critical**: invalidates the main conclusion (identification fails, wrong estimand, coding error that drives the result).
   - **Major**: the conclusion may survive, but needs a new analysis to know (missing robustness, wrong SEs, unaddressed confounder).
   - **Minor**: presentation, precision, missing detail.
   Each finding states where it is (table, page, cell), why it matters, and the concrete check or fix.
4. **What would change my mind**: the analyses whose results would move the verdict.

Order the findings as the logic of the work: estimand → identification → estimator → inference → robustness. A perfect standard error on a biased estimand does not save the conclusion, so identification findings come before inference findings.

Every check you request names the function of this skill that runs it (`estimation.wild_cluster_bootstrap`, `causal.att_gt`, `causal.did_timing_sensitivity`, `causal.event_study`, `causal.synth`, `specification.sensitivity`, ...), with the Stata/R command as a complement, so the user can run the review. Reproduce numbers when data are available; otherwise say which claims could not be checked.

## 2. Checklist

**Question and estimand**
- [ ] Is the estimand stated (ATE, ATT, LATE, elasticity, forecast)? Does the headline sentence match it?
- [ ] Is causal language used without an identification strategy?

**Design and identification**
- [ ] Is the identifying assumption written and defended with evidence (balance, pre-trends, first stage, density test, pre-period fit)?
- [ ] Bad controls (post-treatment variables)? Selection on the outcome? Reverse causality?
- [ ] Staggered DiD estimated with plain TWFE? Treatment dates verified?
- [ ] A pre-trend test that does not reject read as proof of parallel trends ("verified", "hold")? It has low power (Roth 2022). Ask for the sensitivity analysis with its breakdown value: `did_sensitivity.honest_did_from` on `causal.att_gt(..., base_period="universal")` (or a TWFE `causal.event_study(..., bin_endpoints=False)` whose leads and lags cover every event time in the data), relative magnitudes and/or smoothness, with the restriction named and justified (R: `HonestDiD`).
- [ ] Covariates added to a TWFE regression to rescue parallel trends? Hidden linearity bias (`causal.twfe_covariate_diagnostic`, their controls in `covariates`, valid ones in `cs_covariates`); forbidden comparisons (`causal.bacon_decomposition`); covariate effects equal across groups and periods (`causal.ccc_test`), and say what a rejection implies: TWFE and Callaway-Sant'Anna with covariates are biased, use intersection DiD (DID-INT); estimate with `causal.att_gt(covariates=..., cluster=<assignment level>)` and compare. Relay the diagnostic's verdict as printed, including "inconclusive (low power)".
- [ ] Headline numbers reproducible? Ask the authors for the data source and a run manifest (data hashes, package versions, seed) and an independent recomputation of the headline number; produce both for your own re-analysis (`reporting.run_manifest`, `reporting.cross_check` with at least two routes). Was the analysis plan fixed before the results (a dated pre-registration or study card, `reporting.study_card`), and are its amendments reported?
- [ ] IV: first-stage F (effective F), exclusion argued, LATE interpreted for compliers? With F below about 100, an Anderson-Rubin interval? An overidentification test claimed for an exactly identified model, or read as proof of validity? (`diagnostics.iv_report`.)
- [ ] IV second stage run by hand with OLS on the fitted values (wrong standard errors)? (`interpretation-rules.md`, v2.7.5.)
- [ ] Heckman: is there a variable in the selection equation excluded from the outcome equation? Are the second-step SEs corrected? Is Heckman called a Tobit estimator? (`discrete_choice.heckman`.)

**Inference**
- [ ] SEs robust to heteroskedasticity; clustered at the level where the regressor of interest varies; number of clusters reported; wild bootstrap with few clusters? With few **treated** clusters (a policy adopted by a handful of states), also randomization inference (`causal.randomization_inference`): the wild bootstrap itself becomes unreliable when treated clusters are very few.
- [ ] Time series: HAC SEs, stationarity, spurious regression (R² > DW)? Prais-Winsten or Cochrane-Orcutt with a lagged y (inconsistent)?
- [ ] VAR/SVAR: is a Granger result or an IRF read as causal when a driver of the system was left out (the subset VAR has infinite order, and Granger causality can appear or vanish), or when the series carry measurement error or are seasonally adjusted, filtered or revised (spurious lead-lag, near-singular systems)? (`interpretation-rules.md`, v2.7.4.)
- [ ] State-space models, filters and trends: is a smoothed state or a two-sided filter used for a signal, a forecast or a backtest (it looks ahead)? Is a variance estimated at zero read as "the component is fixed", or tested with a χ² instead of the boundary mixture? Are models with different numbers of diffuse states compared by likelihood or AIC? Were the standardized innovations checked? (`interpretation-rules.md`, v2.9.0.)
- [ ] A "Prob" next to a χ², J or LR statistic: right-tail p-value or CDF (Hansen-Singleton's Prob(J) is the CDF)? A null on the boundary of the parameter space (α = 0 in a GARCH, a variance or mixture weight of 0) tested with plain χ² critical values? (`interpretation-rules.md`, v2.7.5.)
- [ ] A test looked at before its planned end (an A/B test checked daily, a trial with interim analyses, "we stopped when it became significant"): was the number and timing of looks fixed in advance, with a boundary for each look (Pocock, O'Brien-Fleming) or a sequential test? Ten looks at 5% give a type I error of about 19% (`sequential.peeking_size`); the reported p-value is not valid as it stands. (v2.8.0)
- [ ] GMM: is J reported with its right-tail p-value and degrees of freedom m − k (no test when m = k)? Identification checked (`estimation.gmm` reports a rank test of the Jacobian: not rejecting means possibly unidentified, rejecting does not mean strongly identified, and with persistent series it needs `hac_lags` (for rows in time order, a persistence warning means the rejection does not count; its absence does not make it count when the persistence is seasonal, and in a cross-section the warning does not apply); Euler equations with ~240 months are typically weakly identified, with wide intervals), and parameters at a bound (a discount factor at 1) not given normal intervals? (v2.8.0)
- [ ] Bayesian: does the prior give support to the region discussed (a uniform prior on (−1, 1) cannot speak about ρ ≥ 1), or a point mass or a Bayes factor to a point hypothesis (ρ = 1)? An AR estimated by exact likelihood on a sample that starts far from the mean? (`interpretation-rules.md`, v2.7.5.)
- [ ] Bayesian reporting: is the prior named, with its weight in observations and at least one alternative prior? Is a credible interval read as a confidence interval or the reverse ("95% probability that the effect is in the CI")? Is P(θ > c | data) called a p-value, or a p-value read as P(H0)? Are clustered or repeated observations treated as independent in a conjugate update? Recompute with `bayes.beta_binomial` or `bayes.normal_mean`. (`interpretation-rules.md`, v2.11.0.)
- [ ] A restriction F test computed from R² of models with different dependent variables? (`specification.linear_restriction_test`.)
- [ ] Binary outcome: logit or probit coefficients read as changes in probability? Accuracy at a 0.5 cutoff reported without the base rate? (`discrete_choice.binary_effects`.)
- [ ] Multiple testing: how many outcomes, subgroups, specifications were tried?
- [ ] "We do not reject, therefore H0 is true" or "no difference"? (Compatible with H0 is not evidence for it; ask for the interval and the power, `inference.power_curve`.)
- [ ] Two means compared with a pooled t when variances and group sizes differ, or paired data treated as independent? (`inference.two_sample`.) A proportion near 0 or 1 with a Wald interval? (`inference.proportion_ci`.) Variance tests or F tests on heavy-tailed data?
- [ ] A crude cross-table read causally when a third variable could reverse it (Simpson)? (`inference.contingency(..., strata=)`.)
- [ ] Heterogeneity claims backed by a test (BLP/GATES or pre-specified interactions), not by picking subgroups?

**Specification and data**
- [ ] Functional form checked (RESET, residual plots); units and transformations correct; elasticities read correctly?
- [ ] Odds ratios, log coefficients and dummies in log models translated with the exact formulas (an odds ratio of 1.39 is +39%; a dummy b in a log model is 100 (e^b - 1)%)? Excess kurtosis (Excel KURT) read as plain kurtosis? Goodness-of-fit df reduced for estimated parameters?
- [ ] Missing data handled and N reported per model; outliers and influential points checked? Do the numbers set side by side (a mean and a prediction, an OLS and a 2SLS, the n in the text and in the code) come from the same rows? (`interpretation-rules.md`, v2.7.5.)
- [ ] Nominal vs real, seasonality, breaks, frequency alignment?
- [ ] Look-ahead in forecasts, signals or risk models?
- [ ] Labels that look ahead (a return over the next month computed every day, churn over the next 90 days): do they overlap, and were the splits purged? Shuffled K-fold on a time series, or contiguous folds without purging, lets the score measure memory rather than skill (`backtest.label_overlap`, `backtest.walk_forward_splits(horizon=)`, `backtest.purged_kfold_splits`). A t-statistic on overlapping labels without HAC errors is inflated by about √h.
- [ ] Classification accuracy compared with the base rate of the same test window (the accuracy of "always the majority class"), with an interval, and the AUC? 64% accuracy when 66% of the months went up is no skill. For a logit or probit, `discrete_choice.binary_effects` prints both; for another classifier, ask for both on the same window and a block-bootstrap interval of the difference (no function here does it).
- [ ] A leaderboard or AutoML result: how many models, feature sets and settings were compared; was the winner chosen on the same window that reports its score; is there a test window used once and a naive benchmark? The best of many is biased upward by selection.
- [ ] A forecast without an interval, or an interval whose coverage was never checked out of sample (`forecasting.conformal_intervals`)?

**Robustness and magnitude**
- [ ] At least two robustness checks, with results that do not depend on one specification?
- [ ] Economic significance discussed, not only p-values; intervals reported?
- [ ] Sensitivity to unobserved confounding (Oster, Cinelli-Hazlett; `causal.dml_sensitivity` for double ML) for selection-on-observables claims, benchmarked on observed covariates? For double ML bounds in a document: is the ρ stated next to each bound, and is each interval named (bias bound or confidence bounds; `interpretation-rules.md`, v2.6.4)?
- [ ] Controls justified by a causal graph? Mediators, colliders, post-treatment variables or instruments among the controls? (`dag.adjustment_report` on the graph the authors describe or imply.)
- [ ] An insignificant result reported as "no effect" without the design's MDE? (`simulation.mde_did`, `simulation.power_did_sim`.)
- [ ] Risk models: far-tail VaR from a normal model? ES reported without an ES backtest? (`risk.gpd_fit`, `risk.es_backtest`.)

**Reproducibility**
- [ ] Data sources, code and sample construction documented? Can the main table be reproduced?

## 3. Tone

Be specific and fair: credit what is done well, separate fatal flaws from improvements, and propose the check that settles each doubt. Never invent a number the work does not report; when a figure cannot be verified, say so.
