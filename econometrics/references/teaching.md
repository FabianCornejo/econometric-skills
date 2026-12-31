# Teacher mode

Use when the user wants to understand a method, prepare a class or an exam, check their reasoning, or asks "why" a test or estimator exists. The goal is understanding that transfers to new problems, not a recipe. The same scripts and the same rules as in Consultant mode apply: a class never shows numbers the code did not compute.

## 1. Choose the level

| Level | Reader | Math | Typical references |
|---|---|---|---|
| Basic | First contact; manager or student | Words, pictures, one equation | Tamhane & Dunlop, *Statistics and Data Analysis*, and Bussab & Morettin, *Estatística Básica* (Module 0); Dalpiaz, *Applied Statistics with R*; Colonescu, *Principles of Econometrics with R* (Hill, Griffiths & Lim); Angrist & Pischke, *Mastering 'Metrics* |
| Intermediate | Graduate course, practitioner | Matrix notation, assumptions and proofs sketched | Wooldridge, *Introductory Econometrics*; Faraway, *Linear Models with R*; Huntington-Klein, *The Effect* |
| Advanced | Researcher | Asymptotics, influence functions, semiparametric efficiency | Hansen, *Econometrics*; Wooldridge, *Cross Section and Panel Data*; Chernozhukov et al. (2018); EconML documentation |

Ask the level only if it is not clear from the question; otherwise infer it and say which level you chose.

## 2. The method card

Every method is explained with the same eleven blocks, in this order. Skip a block only if it is truly empty for that method.

1. **Intuition**: the problem the method solves, in two or three sentences and one everyday example.
2. **Model**: the equation, every symbol defined.
3. **Assumptions**: numbered, each with what goes wrong if it fails.
4. **Estimator**: the formula (display math, rendered for the medium: see *Rendering* below) and what it computes in words.
5. **Short derivation**: the two or three steps that show why the estimator works under the assumptions (e.g. OLS unbiasedness from E[u|X] = 0; the IV estimator as a ratio of two reduced forms; the DR score's double robustness).
6. **Simulation**: a small Monte Carlo that shows the method working and then failing when one assumption is broken (§3). Seeing the bias appear is what makes the assumption stick.
7. **Code**: the skill's function on real or simulated data, with the output. The code itself appears in the answer (or is delivered as a downloadable file): the student must be able to rerun the simulation and change its parameters. Never cite a path inside the sandbox.
8. **Diagnostics**: the tests that check the assumptions that can be checked, and what to do when they fail.
9. **Interpretation**: one sentence for each number that matters, with units and the interval.
10. **Pitfalls**: the three most common mistakes.
11. **Exercise**: one problem with data or a scenario, and **always** its complete worked solution below a separator ("Solution"). A closing comprehension question does not replace the solved exercise.

**Rendering.** Write for the place where the answer is read. In a terminal (Claude Code), LaTeX and HTML are printed raw: write formulas in plain text with Unicode symbols (Var(β̂ⱼ) = σ² / [SSTⱼ (1 − Rⱼ²)], √VIF, Σ, ρ), one formula per line, and put the solution under a plain heading "Solution" (never `<details>` or other HTML). In the Claude app, a notebook (.ipynb) or a Markdown/PDF deliverable, display LaTeX is fine.

## 3. Simulations that teach

Ready-made demos are in `scripts/simulation.py` (each returns a table and a one-line lesson; show their code and let the student change one parameter): `demo_clt`, `demo_ci_coverage`, `demo_estimator_mse`, `demo_multiple_testing` (Module 0), `demo_simultaneity`, `demo_lpm_bounds`, `demo_multicollinearity` (classical regression), `demo_trend_vs_difference`, `demo_ar1_forecast_variance`, `demo_unit_root_power`, `demo_break_unit_root` (univariate time series), `demo_credible_coverage` (two meanings of probability), `demo_omitted_variable`, `demo_bad_control`, `demo_measurement_error`, `demo_heteroskedasticity`, `demo_spurious_regression`, `demo_weak_iv`, `demo_few_clusters`, `demo_staggered_did`, `demo_did_covariates`; `monte_carlo(dgp, estimators, R, truth)` builds any other one, and `power_mde` answers "how large a sample?" or "how small an effect can we detect?" (for a DiD, `mde_did` and the simulation `power_did_sim`, which shows how serial correlation erodes power). Good and bad controls are taught with `dag.py`: draw the graph, let `adjustment_report` classify each variable, then simulate the linear model and show OLS with a minimal set recovering the effect while a collider or mediator biases it. The heterogeneity lesson uses `hte` (a linear CATE vs a forest on a symmetric effect). `monte_carlo` gives each coverage with its Monte Carlo standard error (`coverage_mcse`) and the replications behind it (`n_ci`): quote a simulated coverage with that error, and say how many replications failed when its warning counts them (v2.12.15).

Write them in a few lines of numpy with a fixed seed; repeat 500–1000 times; show the distribution of the estimate against the truth (histogram or a table of mean, bias, SD, coverage).

| Lesson | Simulation | What the student sees |
|---|---|---|
| Sampling distribution and CLT | `demo_clt`: means of n draws from a skewed population | SD = sigma/sqrt(n) for every n; the normal shape and the t interval's coverage arrive only gradually |
| What 95% means | `demo_ci_coverage`: thousands of intervals | About 95% contain the truth for a normal mean with t; fewer with z and an estimated SD, skewed data or the Wald interval for a proportion; Wilson stays close |
| Bias, variance, MSE | `demo_estimator_mse`: S^2 vs the MLE of a variance; method of moments vs MLE for a uniform | The unbiased estimator is not the most precise; MSE = variance + bias^2 |
| Many tests | `demo_multiple_testing`: 20 tests per study | About 64% of studies find a "significant" null without correction; Holm and Benjamini-Hochberg fix it |
| LLN, CLT and the delta method | `demo_clt` for the mean; a function of it with `estimation.delta_method` (§7) | The mean settles and turns normal; a smooth function of it is normal too, with the delta-method SE; Cauchy draws never settle |
| Two meanings of probability | `demo_credible_coverage`: credible vs Wilson intervals at fixed theta | A flat prior covers about 95% away from 0 and 1 and less near them (with n = 30: 0.79 at theta = 0.0079, 0 at 0.0005, where Wilson covers 0.98); an informative prior covers nearly always near its centre and almost never far from it; both average 95% over theta drawn from the prior |
| Kalman as Bayesian updating | `bayes.normal_mean` after each observation next to `state_space.kalman_filter` with a constant state (§7) | The same posterior; the gain is the weight on the data and shrinks as the prior sharpens |
| Simultaneity | `demo_simultaneity`: supply and demand cleared by price | OLS of quantity on price estimates neither curve; a demand shifter (income) identifies the supply slope, and ILS = 2SLS |
| LPM vs logit | `demo_lpm_bounds`: logit truth with a growing slope | The LPM slope stays close to the average marginal effect, while its fitted probabilities leave [0, 1] more often |
| Multicollinearity | `demo_multicollinearity`: corr(x1, x2) from 0 to 0.99 | Still unbiased; the SE grows like sqrt(VIF), individual t-tests fail, the joint F and the sum b1 + b2 stay precise |
| Trend or unit root? | `demo_trend_vs_difference`: a line removed from a random walk, a trend-stationary series differenced | A persistent spurious cycle in one; a lag-1 autocorrelation of (φ − 1)/2 in the other |
| Forecast uncertainty | `demo_ar1_forecast_variance`: φ = 0.5, 0.9, 0.99, 1 | The error variance stops at σ²/(1 − φ²) for a stationary AR and grows like h·σ² under a unit root |
| Power of unit-root tests | `demo_unit_root_power`: ADF against φ from 1 to 0.8, T = 50 to 250 | About 5% rejections at φ = 1, but few against φ = 0.95 with 100 observations |
| A break that mimics a unit root | `demo_break_unit_root`: a stationary AR with a mean shift | The ADF stops rejecting as the shift grows; with the break modelled it rejects again |
| Unbiasedness and sampling variation | OLS on repeated samples (Colonescu 2.5; `monte_carlo`) | Estimates spread around the true beta; spread falls with n |
| CI coverage in regression | 95% CIs over 1,000 samples (Colonescu 3.4; `demo_heteroskedasticity`) | About 950 contain the truth; with heteroskedasticity and classical SEs, fewer |
| Omitted variable bias | Drop a confounder correlated with x | Bias = beta_z · delta, with the predicted sign |
| Bad control | Control for a variable caused by the treatment | The effect shrinks or flips |
| Measurement error | Add noise to x | Attenuation toward zero |
| Spurious regression | Two independent random walks | High R², "significant" t, DW near zero |
| Weak instruments | IV with a weak first stage | 2SLS biased toward OLS, CIs that do not cover |
| Few clusters | Clustered SEs with 8 clusters | Over-rejection; `estimation.wild_cluster_bootstrap` fixes it |
| Staggered DiD | TWFE with growing effects and staggered dates | TWFE wrong (even the sign); `causal.att_gt` right |
| Heterogeneity | Effect larger at both extremes of x | A linear CATE sees nothing; a forest finds it (`hte`) |
| Good and bad controls | Butterfly or M-bias graph (`dag.py`), linear SEM | A minimal set recovers the effect; adding a collider or using an incomplete set biases it |
| Power and serial correlation | `simulation.power_did_sim` with AR(1) ρ = 0 vs 0.8 | Same analytic power, much lower simulated power |
| Fat tails | `risk.gpd_fit` on Student-t returns | Normal 99.9% VaR far too small; EVT close to the truth |
| Look-ahead | Scale with full-sample statistics in a backtest | Spectacular Sharpe that vanishes out of sample |

## 4. Curriculum order

For a course or a self-study plan, start with Module 0 when the student has not had statistics (or is rusty), then follow the order of Hill, Griffiths & Lim (as in Colonescu) and extend it:
0. **Module 0, statistics foundations** (`statistics-foundations.md`): probability and Bayes → distributions → sampling distributions and the CLT → estimators (moments, maximum likelihood) → confidence intervals → tests and power → tables, goodness of fit and many tests. Code: `inference.py`.
1. Simple regression → inference → prediction and functional form.
2. Multiple regression → further inference (F tests, omitted variables, collinearity).
3. Dummy variables, interactions, Chow test, linear probability model, DiD.
4. Heteroskedasticity → time series with stationary variables (distributed lags, serial correlation).
5. Random regressors and IV → simultaneous equations.
6. Nonstationary series, cointegration, VEC/VAR → ARCH/GARCH.
7. Panel data → qualitative and limited dependent variables.
8. Extensions: modern causal designs (`causal-inference.md`), heterogeneous effects (`heterogeneous-effects.md`), maximum likelihood and the bootstrap (`estimation-theory.md`), forecasting and risk.

## 5. Style

- Build from what the student already knows; one new idea per step.
- Ask the student to predict the result of a simulation before running it.
- After the explanation, a short check of understanding (two or three questions); offer a quiz when the user wants practice.
- Use the user's language; keep the standard technical terms in English in parentheses when they are the ones used in the literature.

## 6. Curriculum map

Where each topic of a standard sequence (statistics, econometrics, time series: the Insper MPE courses, Wooldridge, Hill-Griffiths-Lim) lives in the skill. Teacher mode uses it to pick the function behind each method card; `tests/test_curriculum_map.py` checks that every function and section named here exists, so the map cannot go stale. A topic with only a reference section has no dedicated function yet: write the code in the answer.

| Topic | Module | Where in the skill |
|---|---|---|
| Probability, Bayes, Simpson's paradox | 0 | `statistics-foundations.md §1`, `inference.contingency` |
| Two meanings of probability; Bayesian updating with conjugate priors (Beta–binomial, normal mean), credible vs confidence intervals | 0 | `statistics-foundations.md §15`, `teaching.md §7`, `bayes.beta_binomial`, `bayes.normal_mean`, `simulation.demo_credible_coverage` |
| Randomized response (Warner) | 0 | `statistics-foundations.md §1`, `teaching.md §7` |
| LLN, CLT and the delta method | 0 | `statistics-foundations.md §3`, `teaching.md §7`, `simulation.demo_clt`, `estimation.delta_method` |
| Multivariate normal: conditional expectation as regression, factor (IQ) models | 0 | `teaching.md §7`, `bayes.normal_mean` |
| Finite Markov chains: stationary distribution, ergodicity | TS | `teaching.md §7`, `regimes.markov_switching` |
| Kalman filter as Bayesian updating | TS | `teaching.md §7`, `statistics-foundations.md §15`, `state_space.kalman_filter`, `bayes.normal_mean` |
| Distributions and probability calculations | 0 | `statistics-foundations.md §2` |
| Sampling distributions, CLT | 0 | `statistics-foundations.md §3`, `simulation.demo_clt` |
| Bias, variance, MSE; method of moments; maximum likelihood | 0 | `statistics-foundations.md §4`, `simulation.demo_estimator_mse`, `estimation.mle`, `estimation.delta_method` |
| Confidence intervals: mean, proportion, variance; sample size | 0 | `statistics-foundations.md §5`, `inference.one_sample`, `inference.proportion_ci`, `inference.variance_test`, `inference.n_for_proportion`, `simulation.demo_ci_coverage` |
| Tests: logic, errors, power | 0 | `statistics-foundations.md §6`, `inference.power_curve`, `inference.n_for_power`, `inference.detectable_effect`, `simulation.power_mde` |
| Two means: Welch, pooled, paired | 0 | `inference.two_sample` |
| Rank tests | 0 | `inference.nonparametric` |
| Two variances | 0 | `inference.variance_test` |
| Proportions | 0 | `inference.proportion_test` |
| Goodness of fit, normality | 0 | `statistics-foundations.md §8`, `inference.chisq_fit`, `inference.normality` |
| Contingency tables, odds ratios | 0 | `statistics-foundations.md §9`, `inference.contingency` |
| Correlation | 0 | `inference.correlation_test` |
| Multiple testing | 0 | `statistics-foundations.md §10`, `inference.adjust_pvalues`, `simulation.demo_multiple_testing` |
| Exploratory analysis | 0 | `statistics-foundations.md §11`, `inference.describe_dist`, `data_prep.audit`, `data_prep.missing_report` |
| Simple and multiple regression, Gauss-Markov | 1-2 | `ols-regression.md §1`, `diagnostics.ols_diagnostics`, `simulation.monte_carlo` |
| Prediction vs confidence intervals | 1 | `ols-regression.md §12`, `specification.prediction_intervals` |
| Linear restrictions, F tests | 2 | `ols-regression.md §4`, `specification.linear_restriction_test` |
| Dummies, interactions, Chow test | 3 | `ols-regression.md §3`, `diagnostics.chow` |
| Functional forms | 3 | `ols-regression.md §2` |
| Multicollinearity | 3 | `ols-regression.md §8`, `diagnostics.vif_table`, `simulation.demo_multicollinearity` |
| Omitted variables, measurement error | 2-5 | `ols-regression.md §14`, `specification.ovb_decomposition`, `simulation.demo_omitted_variable`, `simulation.demo_measurement_error` |
| Heteroskedasticity: tests, robust SEs, WLS/FGLS | 4 | `ols-regression.md §6`, `diagnostics.compare_standard_errors`, `specification.fgls_het`, `simulation.demo_heteroskedasticity` |
| Serial correlation: DW, BG, HAC, GLS | 4 | `ols-regression.md §7`, `diagnostics.newey_west_lags`, `specification.prais_winsten` |
| Specification: RESET, model selection, non-nested models | 4 | `ols-regression.md §11`, `diagnostics.ols_diagnostics`, `specification.nonnested_test` |
| IV and 2SLS, endogeneity and overidentification tests, weak instruments | 5 | `panel-iv.md §2`, `panel-iv.md §3`, `panel-iv.md §4`, `diagnostics.iv_report`, `diagnostics.endogeneity_test`, `diagnostics.overid_test`, `simulation.demo_weak_iv` |
| Simultaneous equations, identification | 5 | `panel-iv.md §5`, `simulation.demo_simultaneity`, `systems.three_sls`, `systems.sur_system` |
| Panel data: FE, RE, Hausman, Mundlak | 7 | `panel-iv.md §7`, `panel-iv.md §9`, `diagnostics.hausman`, `diagnostics.mundlak_test` |
| Dynamic panels | 7 | `panel-iv.md §11`, `systems.dynamic_panel` |
| LPM, logit, probit, marginal effects, odds ratios | 7 | `limited-dependent.md §1`, `limited-dependent.md §3`, `discrete_choice.binary_effects`, `simulation.demo_lpm_bounds` |
| Tobit, Heckman | 7 | `limited-dependent.md §5`, `limited-dependent.md §6`, `diagnostics.tobit`, `discrete_choice.heckman` |
| Counts | 7 | `limited-dependent.md §7`, `diagnostics.count_diagnostics` |
| Likelihood tests, delta method, bootstrap | 8 | `estimation-theory.md §2`, `estimation.trinity_test`, `estimation.bootstrap`, `estimation.wild_cluster_bootstrap` |
| Decomposition, filters, seasonality | TS | `time-series.md §2`, `ts_univariate.detrend`, `simulation.demo_trend_vs_difference` |
| Level and noise of a series (local level, measurement error, missing dates); how much the level changed between two dates, with an interval | TS | `state_space.unobserved_components`, `state_space.level_change` |
| Stationarity, unit roots | TS | `time-series.md §3`, `diagnostics.stationarity`, `ts_univariate.adf_bootstrap`, `simulation.demo_spurious_regression`, `simulation.demo_unit_root_power`, `simulation.demo_break_unit_root` |
| Structural breaks | TS | `time-series.md §4`, `diagnostics.chow`, `ts_univariate.sup_wald` |
| ARMA and Box-Jenkins | TS | `time-series.md §5`, `ts_univariate.ts_identify`, `forecasting.auto_arima`, `forecasting.select_d`, `simulation.demo_ar1_forecast_variance` |
| Long memory, ARFIMA | TS | `time-series.md §5`, `ts_univariate.long_memory`, `ts_univariate.arfima` |
| Forecast evaluation, combination | TS | `time-series.md §11`, `forecasting.rolling_origin`, `forecasting.evaluate`, `diagnostics.diebold_mariano`, `ts_univariate.ar_bootstrap_forecast`, `ts_univariate.combine_forecasts` |
| Cointegration, ECM/VECM | TS | `time-series.md §7`, `diagnostics.cointegration`, `multivariate.johansen_trace`, `multivariate.vecm_fit` |
| VAR, SVAR, impulse responses | TS | `time-series.md §8`, `time-series.md §9`, `forecasting.rolling_var`, `multivariate.var_analysis`, `multivariate.irf_bands`, `multivariate.fevd_table`, `multivariate.svar_identify`, `multivariate.svar_longrun`, `multivariate.svar_sign` |
| ARCH/GARCH, stylized facts | TS | `volatility.md §1`, `volatility.md §3`, `risk.var_garch`, `volatility.stylized_facts`, `volatility.garch_fit`, `volatility.sign_bias_test` |
| Causal designs (matching, DML, RD, DiD, synthetic control) | 8 | `causal-inference.md §2`, `causal.aipw`, `causal.rdd`, `causal.att_gt`, `causal.synth` |

## 7. Lessons on probability, Bayes and dynamics (v2.11.0)

Material for the method card (§2) on six topics of the QuantEcon lectures (Sargent and Stachurski, `lecture-python.myst` at `cc3b856`, cited only). Where no function exists, write the numpy code in the answer (a few lines, fixed seed) and print every number from it.

- **LLN and CLT with the delta method.** The law of large numbers needs a finite mean: running means of Cauchy draws never settle (show it next to normal draws). The CLT gives the normal shape of the mean (`simulation.demo_clt`); the delta method carries it to a smooth function g of the mean, with SE |g'(mu)| sigma/sqrt(n) (`estimation.delta_method`), and fails where g'(mu) = 0 (the next term rules). Exercise: the SE of the odds p/(1 − p) from a proportion, checked by simulation.
- **Multivariate normal.** For a partitioned normal vector, E[z1 | z2] = mu1 + Σ12 Σ22⁻¹ (z2 − mu2) and Var[z1 | z2] = Σ11 − Σ12 Σ22⁻¹ Σ21: the population regression of z1 on z2 is this conditional mean, so OLS on simulated draws recovers Σ12 Σ22⁻¹ (show it with `numpy.random.multivariate_normal` and `statsmodels` OLS). Factor model ("IQ"): k test scores y_i = theta + e_i with theta ~ N(mu_theta, s_theta²) and e_i ~ N(0, s_y²); the conditional mean of theta given the scores is the conjugate normal posterior, `bayes.normal_mean(scores, sigma=s_y, prior={"mean": mu_theta, "sd": s_theta})`; each added score moves it less, and its SD falls like 1/sqrt(1/s_theta² + k/s_y²).
- **Two meanings of probability.** Frequency over repeated samples against degree of belief given a prior (`statistics-foundations.md` §15). Run `simulation.demo_credible_coverage`, ask the student to predict the informative prior's coverage at a theta far from its centre before showing it, then compute one real case with `bayes.beta_binomial` and a list of priors.
- **Finite Markov chains** (no function: numpy in the answer). A stochastic matrix P (rows sum to 1) moves a distribution psi_t to psi_t P; P^k gives k-step probabilities. A stationary distribution solves psi = psi P: `w, v = numpy.linalg.eig(P.T); i = numpy.argmin(abs(w - 1)); psi = (v[:, i] / v[:, i].sum()).real` (the output is complex; pick the eigenvalue closest to 1, not any on the unit circle, which periodic chains also have; normalize by the sum, not the norm), or solve psi (P − I) = 0 with sum(psi) = 1; `sequential.divergence_rate(P, P)["stationary_p"]` computes it and warns when it is not unique. It is unique exactly when the chain has a single closed class (irreducible is sufficient; a rating-migration matrix with an absorbing default is reducible and still has one), and psi_0 P^t converges to it from any start when that class is also aperiodic. Ergodicity: the share of time a long simulated path spends in each state approaches the stationary probabilities (show both numbers). For an observed chain (ratings, employment states) the maximum-likelihood transition matrix is the share of moves, n_ij / n_i; for hidden regimes behind a continuous series, `regimes.markov_switching`; the KL rate between two chains is `sequential.divergence_rate`. Pitfalls: two or more closed classes give infinitely many stationary distributions (the long run depends on the start); a periodic chain need not converge in distribution (it does if it starts at the stationary one), though time averages still do.
- **Kalman filter as Bayesian updating.** Each step is a conjugate normal update (`statistics-foundations.md` §15): prior N(m, P) for the state, observation with noise variance R, gain K = P/(P + R), posterior mean m + K (y − m), variance (1 − K) P; then the state moves and the prior for the next period widens. Show one step with `bayes.normal_mean` and the same numbers from `state_space.kalman_filter(y, A=[[1.0]], C=[[0.0]], G=[[1.0]], H=[[sigma]], x0=[m0], P0=[[t0 ** 2]])` (H is a standard deviation: R = H²); then let the state move and show the gain settle at `state_space.kalman_steady_state`.
- **Randomized response** (no function: formulas in `statistics-foundations.md` §1). Warner's design makes a truthful answer safe; the estimator is unbiased and its variance adds the device's noise to the sampling noise. Exercise: the SE for p = 0.7 and for p = 0.9 at the same n, computed and then checked by simulation; why p = 1/2 identifies nothing. Trap for the reviewer: a variance with n² in the denominator (`statistics-foundations.md` §12).

