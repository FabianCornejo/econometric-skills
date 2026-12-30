# Statistics foundations (Module 0)

The layer under every regression: probability, distributions, sampling, estimation and tests. Use it for questions on one or two variables (compare groups, a proportion, a variance, an association in a table, "is this normal?"), for Teacher mode's first module, and whenever a regression result needs its statistical meaning explained. Functions: `scripts/inference.py`; Bayesian updating: `scripts/bayes.py` (§15); teaching demos: `simulation.demo_clt`, `demo_ci_coverage`, `demo_estimator_mse`, `demo_multiple_testing`, `demo_credible_coverage`; estimation engine: `estimation.mle`, `delta_method`, `bootstrap`.

## Contents
1. Probability
2. Random variables and distributions
3. Sampling distributions and the central limit theorem
4. Estimators and how to judge them
5. Confidence intervals
6. Hypothesis tests
7. Which test? (decision table)
8. Goodness of fit and normality
9. Categorical data
10. Many tests at once
11. Exploratory analysis before any model
12. Traps found in course material
13. Bridge to regression
14. Sequential tests, sample size from divergences, and peeking (v2.8.0)
15. Bayesian updating with conjugate priors (v2.11.0)

## 1. Probability

- **Rules.** P(A or B) = P(A) + P(B) - P(A and B); conditional P(A|B) = P(A and B) / P(B); independence means P(A and B) = P(A) P(B), equivalently P(A|B) = P(A). Mutually exclusive events with positive probabilities are *dependent* (one rules out the other).
- **Total probability and Bayes.** P(A) = sum_i P(A|B_i) P(B_i) over a partition; P(B|A) = P(A|B) P(B) / P(A). Typical uses: credit class given a default, condition given a positive test, fraud given an alert. The base rate decides: a 95%-accurate test for a condition with 1% prevalence gives a positive predictive value near 16%.
- **Randomized response** (sensitive questions): with a known randomization probability, the share answering yes identifies the sensitive share (for a fair coin that sends half the people to an innocuous yes/no question, theta = 2 * share_yes - 0.5 when the innocuous yes rate is 1/2).
  - **Warner (1965)**: each person answers, truthfully, "I have the trait" with probability p and "I do not" with probability 1 − p (p ≠ 1/2), chosen by a private device. With λ = P(yes) = πp + (1 − π)(1 − p), the estimator is π̂ = (p − 1)/(2p − 1) + share_yes/(2p − 1), unbiased (it can fall outside [0, 1]: with p = 0.7, any share of yes below 0.3 gives π̂ < 0; report it truncated at 0 or 1, or use the maximum-likelihood estimate on [0, 1], and say so), with Var(π̂) = λ(1 − λ) / [(2p − 1)² n] = [1/(16 (p − 1/2)²) − (π − 1/2)²] / n: the sampling variance (1/4 − (π − 1/2)²)/n plus the price of privacy [1/(16 (p − 1/2)²) − 1/4]/n. Example (computed): p = 0.7, n = 1000 and 40% yes give π̂ = 0.25 with SE 0.0387, 2.8 times the SE of a direct question with the same answer (0.0137), the cost of the privacy that makes people answer. The divisor is n, not n²: a derivation that writes λ(1 − λ)/[(2p − 1)² n²] (seen in course material) understates the variance n-fold (§12).
- **Simpson's paradox.** An association can reverse once a third variable is held fixed (treatment A better within small and large kidney stones, worse overall, because A was used on the harder cases). The crude comparison is confounded; report the stratified one (`inference.contingency(..., strata=)`, Mantel-Haenszel). It is the categorical face of omitted-variable bias (`ols-regression.md` §14).

## 2. Random variables and distributions

- **Expectation and variance rules.** E(a + bX) = a + b E(X); Var(a + bX) = b^2 Var(X); Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y). Law of iterated expectations E(X) = E(E(X|Y)); Var(X) = E(Var(X|Y)) + Var(E(X|Y)). Portfolio of two assets: Var(w X + (1 - w) Y) is minimized at w* = (s_Y^2 - s_XY) / (s_X^2 + s_Y^2 - 2 s_XY).
- **Correlation** is covariance scaled to [-1, 1]; it measures linear association only (zero correlation does not mean independence: Y = X^2 with symmetric X).

| Distribution | Use | Mean | Variance | scipy |
|---|---|---|---|---|
| Bernoulli(p), binomial(n, p) | successes in n independent trials | n p | n p (1 - p) | `stats.binom` |
| Poisson(lambda) | counts of rare events in a fixed window | lambda | lambda (equidispersion) | `stats.poisson` |
| Geometric(p) | failures before the first success, x = 0, 1, ... | (1 - p) / p | (1 - p) / p^2 | `stats.geom(p, loc=-1)` |
| Uniform(a, b) | equal chance on an interval | (a + b)/2 | (b - a)^2 / 12 | `stats.uniform` |
| Exponential(lambda) | waiting time between Poisson events; memoryless | 1/lambda | 1/lambda^2 | `stats.expon(scale=1/lambda)` |
| Normal(mu, sigma^2) | sums and averages (CLT); measurement error | mu | sigma^2 | `stats.norm` |
| Lognormal | positive, right-skewed: incomes, prices, claim sizes | exp(mu + s^2/2) | (e^{s^2} - 1) e^{2 mu + s^2} | `stats.lognorm` |
| Gamma, Pareto | positive skewed amounts; Pareto for power-law tails | | | `stats.gamma`, `stats.pareto` |
| t(df), chi-square(df), F(d1, d2) | sampling distributions of t statistics, variances and their ratios | | | `stats.t`, `chi2`, `f` |

- **Probability calculations** go through the distribution object: `stats.binom(10, 0.55).sf(2)` is P(X >= 3); `stats.poisson(5.3).sf(5)` is P(X > 5); the inverse problem (the reorder point with a 5% stock-out risk) is `stats.norm(mu, sd).ppf(0.95)`.
- **Sums.** The sum of independent Poissons is Poisson (rates add); a linear combination of independent normals is normal; the number of events in t units of time is Poisson(lambda t).

## 3. Sampling distributions and the central limit theorem

- A statistic computed from a random sample has its own distribution across samples. For the mean: E(X̄) = mu and SD(X̄) = sigma / sqrt(n), for any population, which is why precision grows with sqrt(n), not n.
- **CLT**: for i.i.d. draws with finite variance, (X̄ - mu) / (sigma / sqrt(n)) tends to N(0, 1). How fast depends on skewness: a few observations for symmetric data, hundreds for very skewed ones (`simulation.demo_clt` shows the t interval covering less than 95% for a skewed population until n is large). Dependent data (time series) need the long-run variance instead of sigma^2 (`time-series.md`).
- **Normal samples**: (n - 1) S^2 / sigma^2 ~ chi-square(n - 1); (X̄ - mu) / (S / sqrt(n)) ~ t(n - 1); S1^2 / S2^2 over sigma1^2 / sigma2^2 ~ F(n1 - 1, n2 - 1). The t result is robust to moderate non-normality; the chi-square and F results for variances are not.

## 4. Estimators and how to judge them

- **Bias** E(theta_hat) - theta; **variance**; **MSE = variance + bias^2**; **consistency** (theta_hat converges to theta as n grows); **efficiency** (smallest variance in a class; Gauss-Markov for OLS). Unbiased is not best: dividing the sum of squares by n (the MLE) gives a variance estimator with lower MSE than S^2 (`simulation.demo_estimator_mse`).
- **Method of moments**: equate sample moments to their population formulas (uniform(0, theta): theta_hat = 2 X̄; gamma: shape = mean^2 / variance). Simple, consistent, often inefficient.
- **Maximum likelihood**: maximize the log likelihood; the score is its derivative; the Fisher information I(theta) = -E[second derivative]; asymptotically theta_hat ~ N(theta, I(theta)^{-1}), which gives the Wald interval theta_hat +/- z / sqrt(I(theta_hat)). Examples: Poisson lambda_hat = X̄; exponential lambda_hat = 1 / X̄; Pareto with known minimum m, theta_hat = n / sum ln(x_i / m); uniform(0, theta), theta_hat = max(x) (biased down; (n + 1)/n max(x) is unbiased). Any likelihood: `estimation.mle`; a function of parameters (P(X > 20) = (m/20)^theta): `estimation.delta_method`; LR/Wald/LM tests: `estimation.trinity_test` (`estimation-theory.md`).
- **Bayes with a conjugate normal prior**: prior mu ~ N(m0, t0^2), data X̄ ~ N(mu, sigma^2 / n): the posterior mean is the precision-weighted average (m0 / t0^2 + n X̄ / sigma^2) / (1 / t0^2 + n / sigma^2) with variance 1 / (1 / t0^2 + n / sigma^2). The data dominate as n grows. Compute it with `bayes.normal_mean` (§15), which also handles unknown sigma.

## 5. Confidence intervals

- A 95% interval is a procedure that covers the true value in 95% of samples when its assumptions hold; a given interval either contains it or not. Never "95% probability that mu is in [a, b]" (that is a Bayesian credible interval, which needs a prior: §15).
- **Mean**: X̄ +/- t_{n-1} S / sqrt(n) (`inference.one_sample`); z only with sigma truly known. Difference of means: Welch (`inference.two_sample`); paired data: the interval of the differences (`paired=True`).
- **Proportion**: Wilson by default (`inference.proportion_ci`); the textbook Wald interval p +/- z sqrt(p(1 - p)/n) undercovers badly when n p or n (1 - p) is below about 10 (`simulation.demo_ci_coverage`); Clopper-Pearson is exact and conservative; p +/- z / (2 sqrt(n)) is the worst case. Difference of proportions: Newcombe (`inference.proportion_test([x1, x2], [n1, n2])`).
- **Variance**: [(n - 1) S^2 / chi2_{1-alpha/2}, (n - 1) S^2 / chi2_{alpha/2}]; ratio of two variances with F quantiles (`inference.variance_test`), both only for normal data.
- **Sample size** for a margin of error E: n = z^2 p (1 - p) / E^2 (p = 0.5 if unknown; 1068 for E = 3 points at 95%), with the finite-population correction n / (1 + (n - 1)/N) (`inference.n_for_proportion`); for means and experiments, `simulation.power_mde`.

## 6. Hypothesis tests

- **Logic.** H0 is the claim tested (no effect, a given value); the test statistic measures the distance from H0 in standard errors; the p-value is the probability, *if H0 were true*, of a statistic at least as extreme as the one observed. It is not the probability that H0 is true, and not the size of the effect.
- **Errors.** Type I (reject a true H0) has probability alpha, chosen in advance; type II (fail to reject a false H0) has probability beta; power = 1 - beta depends on the true effect, the noise, n and alpha (`inference.power_curve`). A study with low power that does not reject has learned little. For the n needed to detect a given effect, compute it for that effect (`inference.n_for_power(effect, sd)`); do not read it off a table built for other effect sizes.
- **Never "accept H0".** Not rejecting means the data are compatible with H0 and with every value inside the interval. Write "does not reject at 5%", give the interval and, when the question is "is there no effect?", the effect the study could have detected (MDE) or an equivalence test against a margin that matters. For a coefficient already estimated, `inference.detectable_effect(estimate, se, df)` prints the interval and that effect in one call (v2.12.38).
- **One- vs two-sided**: one-sided only when the direction was fixed before seeing the data; for symmetric statistics (t, z) the one-sided p is half the two-sided one when the estimate falls on the predicted side (not for exact binomial, Fisher, chi-square or F tests).
- **Tests and intervals agree** when the interval inverts the same test: a two-sided t test at alpha rejects mu = mu0 exactly when mu0 lies outside the 1 - alpha t interval. Different methods (an exact binomial p-value next to a Wilson interval) can disagree near the boundary.
- **Statistical vs practical significance**: with large n tiny effects reject; with small n large effects do not. Report magnitude, interval and units (`interpretation-rules.md`).

## 7. Which test? (decision table)

| Question | Data | Function | Notes |
|---|---|---|---|
| Is the mean equal to a value? | one sample | `inference.one_sample` | t; z only with known sigma |
| Do two means differ? | two independent samples | `inference.two_sample` | Welch by default; pooled only with equal variances checked |
| Before/after, matched pairs | paired | `inference.two_sample(paired=True)` | removes between-unit variation |
| Same, but skewed data, small n or ordinal scale | | `inference.nonparametric` | Wilcoxon signed-rank / Mann-Whitney; compares distributions |
| Three or more groups | | `linear_models.anova_table`, `pairwise` | Welch ANOVA or Kruskal-Wallis when variances differ |
| Is a variance equal to a value? Two variances equal? | | `inference.variance_test` | chi-square / F need normal data; Brown-Forsythe is robust |
| A proportion; two proportions | counts | `inference.proportion_ci`, `proportion_test` | Wilson, exact binomial, Newcombe, Fisher |
| Are two categorical variables associated? | table | `inference.contingency` | chi-square, Cramer's V, Fisher (2x2), strata (Simpson) |
| Does a model (Poisson, normal...) fit? | data or counts | `inference.chisq_fit`, `normality` | df = k - a - 1 |
| Are two numeric variables associated? | pairs | `inference.correlation_test` | Pearson, Spearman, Kendall with CI |
| Effect of X on Y with controls | | regression (`ols-regression.md`) | the t test is a regression on a dummy |

## 8. Goodness of fit and normality

- **Chi-square goodness of fit** (`inference.chisq_fit`): compare observed and expected counts per cell; pool cells with expected counts below 5; degrees of freedom k - a - 1, where a is the number of parameters estimated from the data (a Poisson fit with lambda estimated loses one more degree of freedom than a fully specified model). For continuous data the result depends on the bins: prefer Lilliefors/Shapiro-Wilk and a QQ plot.
- **Normality** (`inference.normality`): Shapiro-Wilk (best overall power up to n = 5000), Lilliefors (Kolmogorov-Smirnov with estimated parameters; plain KS with estimated parameters is wrong), Jarque-Bera (skewness and kurtosis; asymptotic, poor in small samples), D'Agostino-Pearson. QQ plot: points on the line = normal; an S shape = heavy tails; a curve = skewness.
- **When normality matters**: exact small-sample t, chi-square and F inference on variances, prediction intervals for single outcomes, VaR and other tail measures. **When it does not**: consistency of OLS and large-sample inference with robust SEs; test the residuals, not y.

## 9. Categorical data

- **Independence test**: chi-square = sum (O - E)^2 / E with E = row total x column total / n, df = (r - 1)(c - 1); valid when expected counts are mostly >= 5; otherwise Fisher's exact test (2x2) or pooling. **Cramer's V** = sqrt(chi2 / (n (min(r, c) - 1))) measures strength (0.1 small, 0.3 medium, 0.5 large, as a rough guide). **Adjusted residuals** beyond +/-2 show which cells drive the association.
- **2x2 tables**: difference in proportions (Newcombe CI), relative risk, odds ratio (exp of a logit coefficient; an odds ratio of 1.39 means odds 39% higher, not 139%). Stratified tables: Cochran-Mantel-Haenszel test, Mantel-Haenszel common odds ratio, Breslow-Day test of homogeneity.

## 10. Many tests at once

- With m independent tests of true nulls at 5%, P(at least one rejection) = 1 - 0.95^m (64% for m = 20). This is how "significant" subgroups, factors and specifications appear by chance (`simulation.demo_multiple_testing`).
- **Family-wise error rate** (any false rejection): Bonferroni (p x m) or Holm (step-down, always at least as powerful). **False discovery rate** (expected share of false rejections among rejections): Benjamini-Hochberg; Benjamini-Yekutieli under arbitrary dependence. `inference.adjust_pvalues`; for group comparisons, `linear_models.pairwise`.
- Decide the family and the correction before looking at results, and report how many tests were run. Pre-registration and holdout samples are the stronger fixes.

## 11. Exploratory analysis before any model

Run `inference.describe_dist` (and `data_prep.audit`, `missing_report`) on every variable that enters a model:
1. Units, frequency, nominal vs real, coding of categories and missing values (999, 0, blank).
2. Location and spread: mean vs median, SD vs IQR; a mean far from the median signals skewness.
3. Shape: skewness, kurtosis (normal = 3; *excess* kurtosis, normal = 0, is what Excel's KURT and pandas return), histogram, QQ plot.
4. Outliers by Tukey's fences: check each one (typo, unit error, real extreme); never drop silently; compare results with and without.
5. Pairs: scatter plots and correlations (Pearson and Spearman); cross-tables for categories, with the third variable that could reverse them.
6. Time: plot the series; trends, seasonality and breaks change every later step (`time-series.md`).

## 12. Traps found in course material

Errors seen in real slides and answer keys; Reviewer and Teacher modes catch them:
- "We do not reject H0, therefore H0 is true" (it is compatible with H0; see §6).
- Excel's KURT is *excess* kurtosis: a value near 2 is already heavier tails than normal, not lighter.
- Excel's F test prints "P(F <= f) one-tail" for what is the upper-tail probability; the two-sided p-value is twice the smaller tail.
- A geometric distribution written as theta (1 - theta)^x must start at x = 0 (failures before the first success); starting at x = 1 the probabilities do not sum to 1.
- A dummy's coefficient in a log model is 100 (e^b - 1)%, not 100 b% (-0.2074 means -18.7%, not -20.7%).
- An odds ratio of 1.39 means 39% higher odds, not 139%.
- Testing a restricted model with the R^2 form of the F test after transforming the dependent variable is wrong; use the sums of squared residuals.
- Correct classification at a 0.5 cutoff is not goodness of fit when one class dominates; compare with the base rate.
- Randomized response: a derivation of Warner's variance with n² in the denominator (λ(1 − λ)/[(2p − 1)² n²]) understates it n-fold; the variance of a mean of n answers divided by (2p − 1)² is λ(1 − λ)/[(2p − 1)² n] (§1; seen in the QuantEcon lecture "Randomized Response Surveys", whose final formula is right).
- "There is a 95% probability that the effect lies in this confidence interval": that is the reading of a credible interval, which needs a prior; the confidence interval's 95% is a property of the procedure (§5, §15).

## 13. Bridge to regression

- A two-sample t test (pooled) is OLS of y on a group dummy; Welch has the standard error of that regression with HC2 SEs (its degrees of freedom differ). One-way ANOVA is OLS on g - 1 dummies with the overall F test.
- The correlation r is the slope of the standardized regression, and R^2 of a simple regression is r^2.
- Every regression t test, interval and F test inherits the logic of §5–§6; every regression assumption is a statement about a sampling distribution (§3). Next module: simple and multiple regression (`ols-regression.md`).

## 14. Sequential tests, sample size from divergences, and peeking (v2.8.0)

Functions: `scripts/sequential.py` (`import sequential as sq`). Distributions are scipy frozen distributions.

**Why sequential.** A fixed-sample test chooses n before the data. When observations arrive one at a time (an A/B test, quality control, a trial), Wald's sequential probability ratio test (SPRT) looks after each one and stops as soon as the evidence is strong enough. For the same error probabilities it needs, on average, far fewer observations: for N(0,1) against N(0.5,1) with α = 0.05 and β = 0.10, the fixed test needs 35 and the SPRT about 16 under H0 and 19 under H1 (`sq.n_for_error`).

**The rule.** With log L_n = Σ log f1(x_i)/f0(x_i), reject H0 when log L_n ≥ log((1 − β)/α), accept it when log L_n ≤ log(β/(1 − α)), otherwise take another observation. Wald's guarantees: actual errors α' ≤ α/(1 − β) and β' ≤ β/(1 − α); in practice they are often well below the targets, because log L jumps past the thresholds (overshoot).

```python
import sequential as sq
from scipy import stats
d = sq.sprt_design(stats.beta(2, 5), stats.beta(5, 2), alpha=0.05, beta=0.10)   # thresholds, simulated errors, E[N]
r = sq.sprt(x, stats.beta(2, 5), stats.beta(5, 2))                             # x in arrival order
r["decision"], r["n_stop"]                                                     # "reject H0", "accept H0" or "continue"
```

**Peeking.** Looking at a fixed-sample test several times and stopping at the first p < α is not a test of size α: about 19% with 10 looks at 5% (`sq.peeking_size(10)`), with Pocock's per-look level that would restore 5%. See `interpretation-rules.md`, v2.8.0.

**Divergences.** `sq.divergence(p, q)`: KL both ways (expected log-likelihood-ratio step under each hypothesis; the exponent of one error when the other is fixed, Stein), Jensen-Shannon (symmetric, at most log 2) and the Chernoff information C (the exponent of the smallest average error with equal priors, P_e(n) ≈ exp(−nC)), with the Bhattacharyya distance as a lower bound. `sq.divergence_rate(P, Q)`: the same for Markov chains and Gaussian VAR(1) models, per step.

**Small error probabilities.** Simulating a 1e-6 error with plain Monte Carlo needs millions of draws. `sq.importance_tail_prob` draws from the other hypothesis and reweights by the likelihood ratio (Wald's change of measure), with the SE and the variance gain against plain simulation.

References: Wald (1947), *Sequential Analysis*; Armitage, McPherson and Rowe (1969), *JRSS A*; Pocock (1977), *Biometrika*; Chernoff (1952), *Annals of Mathematical Statistics*; Cover and Thomas, *Elements of Information Theory*; QuantEcon lectures "A Problem that Stumped Milton Friedman", "Statistical Divergence Measures", "Likelihood Ratio Processes", "Mean of a Likelihood Ratio Process".

## 15. Bayesian updating with conjugate priors (v2.11.0)

Functions: `scripts/bayes.py` (`import bayes`). Rules: `interpretation-rules.md`, v2.11.0.

**Two meanings of probability.** A frequentist probability is a long-run frequency: a 95% confidence interval is a procedure that covers the fixed, unknown parameter in 95% of samples. A Bayesian probability describes uncertainty about the parameter itself: a prior distribution is updated by the data, through Bayes' rule, into a posterior, and a 95% credible interval contains the parameter with probability 0.95 *given that prior and these data*. With a flat prior and a large sample the two intervals often share numbers; they never share meaning. `simulation.demo_credible_coverage` shows the difference: over repeated samples at a fixed theta a credible interval covers about 95% with a flat prior away from 0 and 1 (0.92 to 0.98 for theta between 0.05 and 0.5 with n = 30, on a fine grid), nearly always near an informative prior's centre and almost never far from it, and 95% on average when theta is itself drawn from the prior. Near 0 and 1 even the flat prior's equal-tailed interval fails: coverage drops as low as 0.79 just below n·theta ≈ 0.24 (the lower end of the interval after one success; n = 30 and n = 200; just above that point it jumps back to about 0.98), and it is 0 for theta below the interval's lower end when k = 0 (about 0.025/(n + 1)), which is why `beta_binomial` gives the one-sided bound there.

**Conjugate priors.** When the posterior is in the same family as the prior, updating is arithmetic on its parameters:
- **Beta–binomial** (a probability): prior Beta(a, b), k successes in n trials, posterior Beta(a + k, b + n − k). The prior counts like a + b earlier trials with a successes: a prior guess m worth w observations is Beta(m·w, (1 − m)·w) (4% worth 50 visits is Beta(2, 48)). Uniform is Beta(1, 1), Jeffreys Beta(0.5, 0.5). `bayes.beta_binomial(k, n, prior=(a, b), threshold=c, n_new=m)` gives the posterior, the credible interval, P(theta > c | data), the predictive for m new trials (beta-binomial) and the Wilson confidence interval beside it. Example (computed): 12 conversions in 200 visits with a Beta(2, 48) prior give the posterior Beta(14, 236), mean 0.0560, a 95% credible interval [0.0311, 0.0876] and P(theta > 0.05 | data) = 0.63; with a uniform prior, 0.79.
- **Two groups** (a Bayesian A/B test): there is no function; with independent Beta posteriors for A and B, draw from both with numpy (`rng.beta`, many draws, a fixed seed) and report the share of draws with theta_B > theta_A, and the interval of theta_B − theta_A. Stopping the test the first time P(theta_B > theta_A | data) exceeds a threshold does not have a fixed frequentist error rate: looking repeatedly raises the chance of stopping on noise, as peeking at a p-value does (§14); say so if the design was monitored.
- **Normal mean, known sigma**: prior mu ~ N(m0, t0²); posterior normal with the precision-weighted mean of §4 (`bayes.normal_mean(x, sigma=s, prior={"mean": m0, "sd": t0})`). The prior is worth sigma²/t0² observations.
- **Normal mean, unknown sigma** (normal–inverse-gamma): mu | sigma² ~ N(m0, sigma²/n0) and sigma² ~ scaled-inverse-χ²(df0, s0²); the posterior of mu is a Student t and sigma gets its own interval (`prior={"mean": m0, "n0": n0, "df": df0, "scale": s0}`). With `prior="reference"` (p(mu, sigma²) ∝ 1/sigma²) the credible interval has exactly the numbers of the t confidence interval (`inference.one_sample`): the same numbers, a different statement.

**Level** (v2.11.1). Use the functions' 95% (`cred=0.95`, the default) unless the user asks for another level, and state the level in the answer (a 90% interval chosen without a reason reads as a 95% one).

**Reading and reporting.** State the prior and why; say how many observations it is worth (`prior_weight`) and run at least one alternative (pass a list of priors: the functions return a table and the range); P(theta > c | data) is a posterior probability, not a p-value; with k = 0 or k = n report the one-sided bound, which leans on the prior; with clustered or repeated measurements the conjugate posterior is too narrow (like a naive SE); a prior that rules out a hypothesis cannot test it (v2.7.5).

**Kalman filtering is Bayesian updating.** With a prior N(m0, P0) for a state and an observation y = x + noise of variance R, the posterior mean is m0 + K (y − m0) with gain K = P0/(P0 + R), the weight the precision-weighted average gives the data; the posterior variance is (1 − K) P0. `state_space.kalman_filter` repeats this update every period, adding the state's own movement between periods; with a constant state (A = 1, C = 0) it returns the same posterior as `bayes.normal_mean` with known sigma after the same observations (tested). The call is `state_space.kalman_filter(y, A=[[1.0]], C=[[0.0]], G=[[1.0]], H=[[sigma]], x0=[m0], P0=[[t0 ** 2]])`: H is the standard deviation of the observation noise (R = H²), not its variance. The steady-state gain of a moving state is in `state_space.kalman_steady_state`.

**Scope.** Conjugate updates of one probability or one mean. No hierarchical models, Bayesian regression or MCMC (planned separately); for those, say that the skill has no function and write the code.

References: Gelman et al., *Bayesian Data Analysis* (3rd ed.), ch. 2–3; Hoff, *A First Course in Bayesian Statistical Methods*, ch. 3 and 5; Warner (1965), *JASA* 60: 63–69; QuantEcon lectures "Two Meanings of Probability", "Randomized Response Surveys", "A First Look at the Kalman Filter" (`lecture-python.myst` at `cc3b856`, cited only).
