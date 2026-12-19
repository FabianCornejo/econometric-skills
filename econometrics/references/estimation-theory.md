# Estimation engine: maximum likelihood, NLS, delta method, bootstraps, GMM and estimation by simulation

Use when a model is not packaged (a custom count or duration model, a structural demand equation, a likelihood from a paper), when the quantity of interest is a function of parameters (elasticity at a point, long-run multiplier, willingness to pay), or when standard errors are doubtful (few clusters, small samples, unusual statistics). Code: `scripts/estimation.py`. The theory is in Greene (chs. 7, 14), Cameron & Trivedi (chs. 5, 7, 11), Hansen (chs. 10, 22) and Sargent & Stachurski, *Intermediate Quantitative Economics with Python* (lectures "Maximum Likelihood Estimation" and "Which Moments to Match?").

## 1. Maximum likelihood with `mle`

Write the log-likelihood **per observation** (an array of n contributions), not its sum: the contributions are what robust covariances are built from.

```python
import numpy as np
from scipy.special import gammaln
import estimation as est

def ll_poisson(b, X, y):                       # one value per observation
    xb = X @ b
    return y * xb - np.exp(xb) - gammaln(y + 1)

fit = est.mle(ll_poisson, np.zeros(X.shape[1]), args=(X, y), names=names, cov_type="sandwich")
fit["table"]; fit["converged"]; fit["step_se"]; fit["aic"]
```

- **Units and convergence**: the derivative steps are chosen for each parameter by stability, so, with starting values in the unit of each parameter, the estimates, the standard errors, `converged` and the warnings are the same whether a rate is per second or per day and whether returns are in decimals or in percent (a starting value of exactly 0 carries no unit: with a regressor in units of 1e6 or more, start from a value of the right order). `fit["step_se"]` is how far one more Newton step would move a parameter, in its own standard errors: `converged` is True below 1e-4, and above 1e-3 a warning says the gradient is not zero there. It is NaN when the Hessian at the solution is not negative definite or not finite (not a maximum, a parameter that is not identified, or an estimate at the border of the domain; a warning says so): the fit is then reported as not converged and every standard error is NaN. A warning that the numerical Hessian is not stable means the Hessian-based standard errors are approximate: pass `score=` (the warning measures the diagonal; the cross terms are not checked). Contributions of about 1e7 or more in absolute value, such as a constant added to each one, leave the numerical derivatives little to work with: drop the constants that do not depend on the parameters. `trinity_test` reports NaN, with a warning, for a statistic that rests on a fit that did not converge, for LR and Wald when the restricted fit has the higher log-likelihood (the unrestricted search stopped at a local maximum), and for the LM when the observed information at the restricted estimates is not positive definite (a likelihood that is not concave, with H0 far from the estimates).

- **Optimizer**: `method="newton"` (Newton-Raphson with step halving: fast and exact near the optimum; falls back to BFGS if the Hessian is not negative definite) or `"bfgs"`. Try several starting values when the likelihood may have local maxima (mixtures, switching models).
- **Covariance** (`cov_type`):

| Option | Formula | Valid when |
|---|---|---|
| `"hessian"` | (−H)⁻¹ | The density is correctly specified |
| `"opg"` | (G'G)⁻¹ (BHHH) | Same; worse in small samples |
| `"sandwich"` | H⁻¹ (G'G) H⁻¹ | The density is a working approximation but the moment it targets is right (QMLE: Poisson for overdispersed counts, normal for non-normal errors) |
| `"cluster"` | H⁻¹ (Σ_g s_g s_g') H⁻¹ · G/(G−1) | Dependence within clusters |

  With `"cluster"`, a parameter that belongs to single clusters (a cluster fixed effect, a dummy for one cluster) has its first-order condition inside its own cluster (and so has a parameter fixed by a constraint that holds inside every cluster), so its summed scores s_g are zero in every cluster and the middle matrix has nothing to measure its uncertainty with. Since v2.12.18 `mle` gives such a parameter NaN and a warning (the rule is the clustered sum of squares of its scores at or under 1e-6 of the plain one: 1.8e-10 at most for cluster effects in converged fits, 2.5e-3 at least for common parameters, that with errors correlated −0.99 inside the cluster). Before, its standard error was rounding or, next to a common slope, |x̄_g| times the slope's standard error: 0.06 to 0.07 against a spread of 0.21 to 0.32 in the estimates.

  A large gap between Hessian and sandwich SEs is itself a misspecification signal (White's information matrix idea).
- **Analytic scores** (`score=`) are faster and more precise than numerical ones; numerical derivatives are central differences with a step scaled to each parameter.
- **Checks to report**: convergence, max |gradient| at the solution, AIC/BIC when comparing non-nested models, and the sandwich SEs when in doubt.

## 2. The trinity: LR, Wald, LM (`trinity_test`)

Test linear restrictions R·theta = r:
- **LR** = 2(ℓ_u − ℓ_r): needs both models; invariant to reparametrization; usually the most reliable.
- **Wald** = (Rθ̂ − r)'[R V R']⁻¹(Rθ̂ − r): only the unrestricted model; not invariant (testing b = 1 and 1/b = 1 can disagree).
- **LM (score)** = s(θ̃)'(−H̃)⁻¹ s(θ̃): only the restricted model; useful when the unrestricted one is hard to fit.

All are asymptotically chi²(q). Close values: the asymptotics are working. Far apart: small sample or awkward likelihood; trust LR, or bootstrap. The restricted model is fit by reparametrizing theta = theta_p + N·phi, with N a basis of the null space of R.

## 3. Nonlinear least squares (`nls`)

For y = f(x, theta) + u with a known f (CES production, logistic diffusion curves, exponential decay, Box-Cox regressions). SEs from the Jacobian J: classical s²(J'J)⁻¹ or HC1 (default). With a linear f the function reproduces OLS exactly. Warnings: a Jacobian condition number above 1e8 means weak identification or bad scaling; results that change with the starting values mean the data do not pin down the parameters.

## 4. Delta method (`delta_method`)

Var(g(θ̂)) ≈ J V J', J = ∂g/∂θ'. Typical uses:

| Quantity | g(theta) |
|---|---|
| Percentage effect in a log-lin model | exp(b) − 1 |
| Long-run multiplier in an ADL | Σb / (1 − Σφ) (also `specification.long_run_effect`) |
| Turning point of a quadratic | −b1 / (2 b2) |
| Willingness to pay, marginal rate of substitution | b_attribute / (−b_price) |
| Elasticity at the means | b · x̄ / ȳ |

The normal approximation is poor for ratios with an imprecise denominator (|b/se| below ~3): bootstrap instead, or report a Fieller interval.

## 5. Bootstrap

- `bootstrap(stat_fn, df, B, cluster=None)`: pairs bootstrap (rows) or cluster bootstrap (whole clusters). Returns SE, percentile and normal CIs and the bias. Resample at the level of independence. Not for time series (use blocks), not for statistics on the boundary of the parameter space, and unreliable with fewer than ~30 clusters.
- `wild_cluster_bootstrap(df, formula, coef, cluster)`: restricted wild cluster bootstrap-t (WCR) for one OLS coefficient. With few clusters the usual CR1 SEs over-reject badly; WCR keeps the size close to nominal with as few as 6–10 clusters. It flips each cluster's restricted residuals by a random weight (Rademacher ±1, or Webb's six-point weights when G < 12, chosen automatically), recomputes the clustered t, and inverts the test for a CI. In the skill's simulations with 8 clusters, CR1 with normal critical values rejected a true null about 20–25% of the time; WCR about 7% (1,000 replications), a small residual over-rejection that grows as clusters get fewer or more unequal. Report the number of clusters and both p-values.

  **Few treated clusters.** For a treatment assigned at the cluster level (a law adopted by some states), the binding number is the treated clusters, not all clusters. With roughly 1–5 treated clusters the wild bootstrap itself can under- or over-reject (MacKinnon & Webb 2017, 2018). Add randomization inference (`causal.randomization_inference`): re-estimate with the treatment reassigned to every (or many random) sets of the same number of clusters and report the rank of the actual estimate; with unequal variances across states, Conley & Taber (2011) or Ferman & Pinto (2019).

Equivalents: Stata `boottest`, R `fwildclusterboot`; MacKinnon, Nielsen & Webb (2023), "Cluster-robust inference: a guide to empirical practice", *Journal of Econometrics*.

## 6. Numerical good practice

- Scale variables so that coefficients are of similar magnitude (`reporting.rescale_hint`): badly scaled problems give inaccurate Hessians.
- Solve linear systems instead of inverting (X'X); for OLS use QR or `lstsq` (statsmodels already does).
- Check identification: a singular or nearly singular information matrix means some parameters are not identified by the data.
- Compare with a packaged estimator when one exists (statsmodels `GenericLikelihoodModel`, `Poisson`, `Probit`): the test suite does this for Wooldridge Examples 17.1 and 17.3.

## 7. Generalized method of moments (`gmm`, v2.8.0)

For a model that delivers moment conditions E[g_i(θ)] = 0 rather than a likelihood: an Euler equation E_t[β (C_t+1/C_t)^(−γ) R_t+1 − 1] = 0 times instruments known at t (Hansen and Singleton 1982), a structural demand equation with instruments, any estimating equation from a paper. Write the contributions, one row per observation:

```python
import numpy as np
import estimation as est

def euler(th, R, cg, Z):                       # n x m: pricing error times each instrument
    gamma, beta = th
    return (beta * cg ** (-gamma) * R - 1.0)[:, None] * Z

fit = est.gmm(euler, [1.0, 0.99], args=(R, cg, Z), names=["gamma", "beta"])   # two-step by default
fit["table"]; fit["j"], fit["j_df"], fit["j_p"]; fit["rank_p"]; fit["warnings"]
```

- **Steps.** `"two-step"` (default): identity (or `weight=`) first, then W = S⁻¹ at the first-step estimate; `"iterated"`: until the estimate stops moving; `"one-step"`: the given weight with sandwich SEs and no J. The first step depends on the units of the moments: scale them, or pass `weight=np.linalg.inv(Z.T @ Z / n)` (the 2SLS weight; statsmodels' NonlinearIVGMM default).
- **S.** Without `hac_lags`, the covariance of the contributions (independent observations, any heteroskedasticity); with `hac_lags=L`, Newey-West (Bartlett) or `kernel="truncated"` (Hansen-Singleton's known MA order; can be indefinite, then floored and flagged). An n-period Euler equation has MA(n − 1) errors: `hac_lags ≥ n − 1`. `center=True` (default) demeans the contributions; statsmodels and Hansen-Singleton do not (`center=False` reproduces them).
- **J** = n ḡ'Wḡ with the last weight, χ²(m − k): **the p-value is the right tail** (`j_p`). Old tables' "Prob" is the CDF (`j_cdf`): Hansen-Singleton's Prob of 0.88 is p = 0.12. With m = k there is no test.
- **Identification.** `rank_stat`, `rank_df` = m − k + 1 and `rank_p` are the Cragg-Donald (1997) minimum-Wald test of rank(D) < k on the Jacobian D = E[∂g/∂θ'] (with `hac_lags`, always on a Bartlett long-run covariance). Not rejecting means the parameters may not be identified: do not report them. **Rejecting does not mean strong identification**: the statistic grows with n under any alternative, so it is not a first-stage F and has no cut of 10 (a linear IV with a first-stage F of 1e8 gives about 40 with n = 100). Judge weakness by the precision you get and by the criterion: plot it over a grid of the parameters, fix one from theory, or use an identification-robust test (Stock and Wright 2000). On Hansen and Singleton's 239 months (the lecture's reconstruction) the rank test rejects with 2 to 6 instrument lags, yet the 95% interval of γ contains 0: that imprecision is what the lecture calls weak identification. **Units:** the statistic does not depend on the units of the moments or on an offset in a regressor up to 1e4, with or without `hac_lags` (to 1e-6; with 3e4 and a statistic near 1, ~1e-5), and the search over directions no longer depends on its random starts; centre a regressor with a larger offset. Moments that do not depend on some parameters are handled exactly, within a search budget (200 subspaces, 150 000 evaluations; past it, as with about 5 or more group dummies in the designs measured, a notice says the statistic is an upper bound): a block of moments in θ1 alone does not hide a weakly identified θ2, a parameter that enters no moment gives a statistic of 0 and the warning, and a regressor in very large units is not taken for a null direction (when the disparity of scale is along a parameter; two collinear regressors in large units that differ by a small component are not covered). **Size with persistent series:** the test's variance is iid without `hac_lags` and Bartlett with them, so persistent derivatives make it over-reject. Measured with an irrelevant instrument, AR(ρ) instruments and regressor, n = 240 (1000 to 2000 samples per cell): at 5%, 0.04–0.07 with iid data, 0.20–0.21 at ρ = 0.5 and 0.85–0.86 at ρ = 0.9 without lags, 0.14–0.15 at ρ = 0.7 and 0.37–0.40 at ρ = 0.9 with 4 lags, 0.16–0.18 at ρ = 0.9 with 12 lags (n = 1000 alike); with n = 240 and 12 lags it is 0.09–0.11 even with little persistence (too many lags for n). `estimation.gmm` warns when the largest lag-1 autocorrelation of the derivatives (`used["rank_test_ac1"]`) is at least 0.4 without lags or 0.6 with them and the statistic, divided by the AR(1) long-run variance factor the kernel misses, no longer rejects: then the rejection is not evidence of identification. In those AR(1) cells a rejection without the warning happened in at most 0.004 of the samples without lags, 0.010 with 4 lags and 0.036 with 12. The check reads the row order as time order and sees only lag-1 persistence. In a cross-section sorted by a variable (iid data, n = 200) the lag-1 autocorrelation was 0.97 and every rejection got the warning, which does not apply there (the statistic itself does not depend on the row order). With seasonal persistence (lag-12 AR 0.9, n = 240, 400 samples) the test rejected in 0.78 of the samples without lags and 0.82–0.88 with 4, 12, 24 or 36 Bartlett lags, almost always without the warning: with strongly seasonal series a rejection is not evidence of identification, whatever the warning says. Hansen and Singleton's derivatives have a lag-1 autocorrelation of about 0.5: without lags the rejection gets the warning; with 4 Bartlett lags it still rejects (p < 1e-4) without it.
- **Bounds.** `bounds=[None, (0, 1)]` keeps β ≤ 1; an estimate at or within one SE of a bound gets a warning: no normal interval there (Andrews 1999).
- **Checks.** `tests/test_estimation.py`: linear two-step GMM against its closed form, exactly identified = IV, HAC against the double sum, Euler equation against statsmodels' NonlinearIVGMM, and a Monte Carlo with γ = 2, β = 0.995 (400 samples of 900 months: 95% CI coverage 0.945 for γ and 0.938 for β, J size 0.035); `tests/test_quantecon_replication.py`: Hansen-Singleton (1982) on the lecture's data. Stata: `gmm`; R: `gmm::gmm`, `momentfit`.

## 8. Likelihood ratio between nested fits (`lr_test`, v2.8.0)

`trinity_test` handles linear restrictions Rθ = r. For restrictions of any form, fit both models with `mle` on the same observations and pass the two results:

```python
fu = est.mle(ll_var, theta_u0, args=(data,))        # unrestricted (e.g. a VAR)
fr = est.mle(ll_model, theta_r0, args=(data,))      # the theory's restricted version
est.lr_test(fu, fr)                                 # LR = 2(l_u - l_r), df = k_u - k_r, right-tail p
```

Hansen and Singleton (1983) test the cross-equation restrictions of a lognormal asset-pricing model against an unrestricted VAR this way (df = the number of restrictions the theory imposes); they print the χ² CDF in parentheses, `chi2_cdf` here. Both fits must use the same rows (a VAR with more lags loses initial rows: trim them first); `lr_test` refuses different n, but cannot see whether two fits with the same n used the same rows. A null on the boundary (a variance of 0): `boundary=True` (50:50 mixture with one restriction, Self and Liang 1987).

## 9. Estimation by simulation: `emm` and `indirect_inference` (v2.12.0)

For a model that can be **simulated** for any parameter value but whose likelihood cannot be written: stochastic volatility, a model with latent states, a structural model solved numerically (search, auctions, dynamic choices). With a likelihood, use `mle`: it is simpler and efficient. Both functions compare the data with simulated data through something that *can* be computed on both: the score of an auxiliary model (`emm`) or a vector of statistics (`indirect_inference`).

**Fixed shocks, always.** The simulator is a function of the parameters and of shocks drawn once (common random numbers). With fresh draws at every evaluation the criterion is jagged, has no derivative and many local minima. Both functions call the simulator twice at the starting value and stop if the two series differ.

### 9.1 Score matching (`emm`; Gallant and Tauchen 1996)

Fit an auxiliary model f(y | x, θ) to the data once, by maximum likelihood: a model with a likelihood that describes the data well (an AR or VAR, a GARCH for returns). Its parameters have no structural meaning. Then choose the structural parameters ρ so that the auxiliary score, evaluated at that θ̃ on a long simulation from the structural model, averages as close to zero as possible in the metric of the score's variance on the data.

```python
import numpy as np
from scipy import signal
import estimation as est

def simulate(rho, shocks):                         # stochastic volatility: y = exp(w) r_y z, w = a w(-1) + r_w eta
    a, r_w, r_y = rho
    z, eta = shocks
    w0 = r_w * eta[0] / np.sqrt(1 - a * a)
    w, _ = signal.lfilter([r_w], [1.0, -a], eta[1:], zi=[a * w0])
    return np.exp(np.concatenate([[w0], w])) * r_y * z

def garch_loglik(theta, y):                        # one log density per observation; unconstrained coordinates
    mu, omega = theta[0], np.exp(theta[1])
    alpha, beta = 1 / (1 + np.exp(-theta[2])), 1 / (1 + np.exp(-theta[3]))
    u2 = (y - mu) ** 2
    s0 = omega / max(1e-8, 1 - alpha - beta)
    s2, _ = signal.lfilter([1.0], [1.0, -beta], omega + alpha * u2[:-1], zi=[beta * s0])
    s2 = np.concatenate([[s0], s2])
    return -0.5 * (np.log(2 * np.pi) + np.log(s2) + u2 / s2)

rng = np.random.default_rng(0)
N = 25 * len(y)                                    # simulated length: the variance is multiplied by 1 + n/N
shocks = (rng.standard_normal(N), rng.standard_normal(N))
fit = est.emm(simulate, shocks, y, garch_loglik, rho0=[0.6, 0.3, 0.5], theta0=[0.0, np.log(0.05), -2.0, 1.5],
              names=["a", "r_w", "r_y"], bounds=[(0, 0.999), (1e-6, None), (1e-6, None)])
fit["table"]; fit["j"], fit["j_df"], fit["j_p"]; fit["quasi_t"]; fit["starts"]; fit["warnings"]
```

- **Why the score.** The expected auxiliary score under the structural model is minus the gradient of the Kullback-Leibler divergence from the structural to the auxiliary model, so matching it to zero looks for the ρ whose projection on the auxiliary family lands where the data's projection landed. The structural model need not be nested in the auxiliary one. If it is nested (smooth embedding), the estimator has the asymptotic variance of maximum likelihood (their Theorem 2); if the auxiliary model only approximates the data well, it is close to that.
- **Variance.** cov = (M'Ĩ⁻¹M)⁻¹ (1 + n/N) / n, M the derivative of the mean simulated score, Ĩ the variance of the score on the data (their Theorem 1). Gallant and Tauchen assume N large enough to ignore simulation; the factor 1 + n/N is the simulated-moments correction of Duffie and Singleton (1993). With N = 20n the standard errors are 2.5% larger than with an infinite simulation; `emm` gives a notice above n/N = 0.1. The factor is a first-order correction: with a short simulation the standard errors are still too small (see "Small samples"), and `emm` warns when N is under 1000 rows. `n` and `N` are the rows the score actually has (an AR(2) score loses two).
- **Weight.** The outer product of the data scores is valid when the scores are not serially correlated, which a well-fitting auxiliary model delivers. Otherwise enrich the auxiliary model, which is the better fix, or pass `hac_lags`. `hac_lags="auto"` (Parzen weights, [n^(1/5)] − 1 lags) is Gallant and Tauchen's rule for scores that are nearly uncorrelated, and it corrects little when they are not: with a = 0.95 in the example above, against a reference from 400 simulated series, the outer-product standard errors of a and r_y are about a third too small and those with `"auto"` (3 lags) still 17% to 18% too small, while with 15 lags they are within 6%. Whatever the weight, `emm` compares the variance it used with a Parzen variance on a wide band (4 [n^(1/5)] − 1 lags, or twice the lags used) and warns, naming the lags to pass, when the excess on some score is above 25% and above 3 standard deviations of that difference under no autocorrelation (3 for one score; with m scores, the normal quantile of the same tail probability divided by m: 3.4 for four, 3.6 for ten). Raise the lags until the standard errors stop changing; a warning that persists says a score has long memory, which only a richer auxiliary model removes. More lags improve the standard errors and do not guarantee them: for a mean with AR(1) errors (closed form; φ = 0.3, 0.6, 0.9 and n = 200, 1000; 400 to 600 samples per cell) the 95% interval covered 0.32 to 0.86 with the outer product, 0.38 to 0.92 with `"auto"`, and 0.85 to 0.95 after following the warning until it stopped (at most 5 calls; 0.85 and 0.90 at φ = 0.9, where the standard errors were still 14% to 32% too small). A band beyond n/4 lags is not compared, so the warning also stops when the sample allows no wider band (with φ = 0.9 and n = 200, 433 of 600 samples ended that way, at 31 lags): the action then names its number as the last step, and with `hac_lags` over about n/8 a notice says that no check was made. No warning is then not a check passed. Measured: under no autocorrelation the wide-band cut gives a warning in at most 1% of samples (n = 200 and 1000, from 1 to 40 independent scores, normal and GARCH; at most 0.65% with scores correlated with each other at 0.5 and 0.95; before the cut depended on m it was 2% to 3.5% with ten scores and 7% to 16% with forty). With a heavier GARCH whose volatility is common to 40 scores it was 1.75%, and the older condition (a short Parzen band over the outer product above 1.25, which has no noise cut) added 1.5% there, and 3% to 10% with n = 20 and ten to forty scores. The cut by the number of scores costs power: for one AR(1) score with φ = 0.3 at n = 200, 67% alone, 52% to 58% among four or ten, 39% and 36% among twenty and forty; with an AR(1) score and the outer product it appears in 91% of samples at φ = 0.4 and n = 200, and in 25% at φ = 0.2 and n = 200 (where the standard errors are 18% too small): mild autocorrelation in a short sample can pass unnoticed.
- **Test of the structural model.** J = n q / (1 + n/N) is χ²(m − k), m auxiliary and k structural parameters, right-tail p-value. A rejection says the structural model cannot reproduce what the auxiliary model sees in the data, and `quasi_t` says which component: constant volatility against GARCH scores gives J = 21 with 3 df and |t| near 3 to 4 on the variance parameters. Not rejecting with an auxiliary model that fits poorly says little. A null that puts the auxiliary pseudo-true value on a boundary (no ARCH effect: α = 0, β not identified) leaves the χ² reference.
- **Identification.** m ≥ k is necessary, not sufficient: a Gaussian AR(2) score has three parameters but sees the stochastic volatility model only through the variance of y, and the search ends at different parameters from different starts. `emm` runs from `rho0` and from `starts` (default 0.75 and 1.25 times `rho0`) and reports NaN standard errors, with a warning, when the rank test of M does not reject rank < k (at 5%, whatever `alpha`), when m = k and the criterion is not zero, when a column of M is zero, or when two starts end at different parameters with criteria within 3.84 (in J units) of each other. The plain formula with a pseudo-inverse printed standard errors of 0.04, 0.007 and 0.04 in that unidentified case. The rank test uses the N simulated draws: it detects a deficient rank, not weak identification. In the one weak design measured (an ARMA(1,1) whose roots nearly cancel, n = 500) weak identification showed as very wide intervals, usually with the bound warning, and a rank test that did not reject in 22% of the samples; the starts disagreed in only 7% of them, so starts that agree are not evidence of identification. Starting values near each other also miss a second answer far away: an MA(1) with bounds that admit |ψ| > 1 has a non-invertible twin with the same criterion, found only from a start near it. Bound the parameters to the region you mean.
- **Small samples and short simulations.** No term is missing from the variance: what is left is second order and falls with N. In an AR(1) inside an AR(2), 1500 samples per cell, the spread of the estimate of ρ₁ over its mean standard error was 1.20 with N = n = 200, 1.11 with n = 200 and N = 400, 1.08 with N = n = 500, 1.01 with n = 200 and N = 4000, and 0.99 with N = n = 2000 (coverage of the 95% interval from 0.917 to 0.950). So simulate long (N of 20n or more, and at least 1000 rows: below that `emm` warns). A long simulation does not cure everything: in an MA(1) through an AR(3) with n = 200 the estimate of σ was biased down by 0.34 to 0.41 of its spread and its interval covered 0.89 to 0.90 for any N. Say so when n is in the hundreds.
- **Requirements the function enforces.** The mean auxiliary score on the data must be zero at θ̃ (within 0.05 of its standard error): pass `theta0=` and let `mle` fit it, or `theta=` with a tight maximizer; an auxiliary estimate on a boundary fails this check (reparametrize). A simulator with discrete choices gives a criterion in steps and a zero derivative: the function says so and reports no standard errors. That check is for a derivative that is exactly zero: with a very long simulation (2 million rows in the case measured) a few simulated points cross the threshold inside the difference step, the derivative becomes noise, and the standard error of that parameter was between 0.66 and 1.31 of the right one, without a warning. Smooth a simulator with thresholds before estimating it here.
- **Checks.** `tests/test_estimation_simulated_edges.py`: both sides of the cut-offs (the 1.25 and the noise cut of the wide band, by the number of scores; n/N = 0.1; N = 1000; one standard error from a bound; the criterion with m = k; the level of the rank test; the same minimum and the criterion gap of the starts), the wide-band warning against the closed-form variance of a mean with AR(1) errors, starts that disagree. `tests/test_estimation_simulated.py`: the numbers printed in the QuantEcon lecture "Which Moments to Match?" (commit `cc3b856`: an AR(1) inside an AR(2), stochastic volatility with a GARCH score, the constant-volatility null, serially correlated scores with outer-product and Parzen weights), with simulators and scores written for the test; the exact expectation of the AR(2) score under an AR(1); invariance to the parametrization of the auxiliary model and to the units of y.

**What the standard errors of `emm` did in a model with a persistent latent variable (v2.12.1 and v2.12.18).** Stochastic volatility (a 0.9, s_w 0.3, s_y 1) through a GARCH(1,1)-t score, N = 25n, per-sample records kept: with `hac_lags="andrews"` the 95% interval of s_y covered 83% (n 1,000), 87% (n 2,000) and 90% (n 20,000), with a bias of −0.10, −0.10 and −0.04; split by the warning about serially correlated scores, 82% and 84%, 86% and 87%, 92% and 86%: the warning does not separate the intervals that miss. The bias was the same with N = 100n and 250n and from the true starting values. The errors of s_y and of a are correlated 0.23, 0.40 and 0.77: scale and persistence are poorly separated through this auxiliary model. Since v2.12.20 every `emm` fit with standard errors carries a notice that says this, and `estimation.sim_bootstrap` does the check: it simulates data sets at the estimate with fresh shocks and estimates again (B = 399 by default), for `emm` and `indirect_inference`. In the same design (396 samples at n 1,000 and 400 at n 2,000, B = 399) its studentized interval covered s_y 89.4% (n 1,000) and 91.0% (n 2,000), against 84.1% and 86.8% for the asymptotic one; the percentile, basic and bias-corrected normal intervals of the same refits covered s_y only 43.5% to 71.2%, because the refits, simulated at an estimate that is less persistent than the truth, spread less than the estimates do. In an AR(1) through `emm` and through `indirect_inference`, where the asymptotic interval is right, the studentized one covered 93.8% to 96.5%. So report the studentized interval, say that it was checked by simulation, and say that for the scale of a persistent latent variable it is still short.

```python
args = dict(simulate=simulate, shocks=shocks, y=y, aux_loglik=garch_t_loglik, rho0=rho0, theta0=theta0, names=names, bounds=bounds, hac_lags="andrews")
bs = estimation.sim_bootstrap(estimation.emm, args,
                              draw_data=lambda g: (g.standard_normal(len(y)), g.standard_normal(len(y))),   # one data set
                              draw_sim=lambda g: (g.standard_normal(25 * len(y)), g.standard_normal(25 * len(y))))  # new shocks
bs["table"]   # estimate, se and bias of the refits, the studentized interval and the asymptotic one
```

`draw_data(rng)` returns the shocks of one data set of the size of y and `draw_sim(rng)` a new `shocks` argument; the function makes the original call itself, so the estimate and the refits share the settings. Refits that fail are counted (a warning above 5%), and a parameter whose refits pile on a bound gets a warning: near a bound the bootstrap is not valid either. No interval of the function knows the bounds (a notice says when the one reported passes one): report it cut at the bound, which does not change its coverage. The percentile one stays inside the bounds but covered a 52% to 70% and s_y 44% to 57% in stochastic volatility, against 89% to 98% for the studentized one: it is not the remedy for a bound. It takes about 7 minutes at n 1,000 and 12 at n 2,000 with the default B = 399 (median per refit on a GitHub Actions runner), and every call with `emm` carries a notice that the remedy is partial. With `procs=` > 1 the functions must be defined at the top of a module (not lambdas, as in the sketch above).

### 9.2 Matching statistics (`indirect_inference`; Gouriéroux, Monfort and Renault 1993; Smith 1993)

Choose a vector of statistics computed the same way on data and on simulated data: the estimates of an auxiliary model (an AR by least squares), or chosen moments (variance, autocovariances, kurtosis), which is the simulated method of moments. Minimize the distance between the data's statistics and their average over H simulated data sets.

```python
def simulate_ma1(rho, e):                          # y = sigma (e_t + psi e_{t-1}); e has one entry more than y
    return rho[1] * (e[1:] + rho[0] * e[:-1])

def statistic(y):                                  # AR(3) by least squares and the residual sd
    X = np.column_stack([y[2:-1], y[1:-2], y[:-3]])
    b = np.linalg.lstsq(X, y[3:], rcond=None)[0]
    return np.append(b, np.sqrt(np.mean((y[3:] - X @ b) ** 2)))

shocks = [rng.standard_normal(len(y) + 1) for _ in range(10)]          # H = 10 simulated sets of the size of the data
cov_shocks = [rng.standard_normal(len(y) + 1) for _ in range(200)]     # for the covariance of the statistic
fit = est.indirect_inference(simulate_ma1, shocks, y, statistic, rho0=[0.3, 0.8], cov_shocks=cov_shocks,
                             names=["psi", "sigma"], bounds=[(-0.99, 0.99), (1e-6, None)])
fit["table"]; fit["statistic"], fit["simulated"], fit["distance_t"]; fit["j_p"]
```

- **Covariance of the statistics**: one of `cov=` (the covariance of the auxiliary estimates, already divided by n; it must be a positive definite matrix, and a `cov` that was not divided by n is not detected), `influence=` (the contributions of the observed data, one row per observation; HAC with `hac_lags`), or `cov_shocks=` (simulated data sets of the size of the data, re-simulated at the estimate, in two steps). Without one there are estimates and no standard errors.
- **Which one.** For moments of a time series (variance, autocovariances) use `cov_shocks`: the contributions are serially correlated and their plain variance is wrong. In an AR(1) with ρ = 0.9 matched by its variance and two autocovariances (n = 1000, 1000 samples), `influence=` without lags covered ρ in 0.85 of the samples with a J that never rejected, with `hac_lags="auto"` (2 lags) in 0.92, with 30 lags in 0.92 with a J of the right size; `cov_shocks` with 200 sets covered 0.95 and 0.95. The function warns in that case (the wide-band comparison of §9.1). The number of sets in `cov_shocks` has to grow with the number of statistics: the inverse of a covariance estimated from B sets is too large by (B − 1)/(B − m − 2) on average, so the standard errors are too small by the square root of that and J too large by it. Measured: with 4 statistics (an MA(1) through an AR(3), n = 400), 13% to 17% too small with 20 sets, 4% to 5% with 60, right with 200; with 20 statistics (independent means, n = 200) and 60 sets, 19% too small, coverage 0.81 and a J that rejected in 36% of the samples; with 200 sets, coverage 0.92 and 11.5%. The function accepts 20 sets and warns under the larger of 60 and 20 per statistic, with a floor for the size from the formula: the noisy weight also spreads the estimate, so the deficit against the spread of the estimates is larger when the sets are barely more than the statistics (39% measured against 28% from the formula with 13 statistics and 30 sets; 9% against 7% with 7 and 60). Since v2.12.1 the function corrects that average with the efficient weight (J divided by (B − 1)/(B − m − 2), the covariance multiplied by it, `used["cov_shocks_factor"]`). Measured in two designs (an AR(1) with n = 500 matched by 2, 4 or 8 autocorrelations, 300 samples per cell; a location-scale model with skewed shocks and 4 or 8 statistics, 500 to 1000 samples): with 2 and 4 statistics J/df went to 0.88–1.05 and the standard errors over the spread of the estimates to 0.95–1.03, within the simulation error of the cells with 1000 sets; with 8 statistics and 20 to 60 sets the standard errors stayed at 0.83 to 0.95 of the spread of the estimates (0.92 to 1.09 with 1000 sets) and J rejected 7% to 10% at 5% (8% and 2.5% with 1000 sets), part of it the extra spread a noisy weight gives the estimate. The figures above are from before the correction. With `weight=` the covariance is not inverted: there is no such bias (sandwich standard errors over the spread 1.02 and 1.03 in those two cells), only a notice that they are noisier, and a covariance of short rank is accepted.
- **Variance**: (B'ΩB)⁻¹B'ΩVΩB(B'ΩB)⁻¹ (1 + n/N), B the derivative of the simulated statistics; with H sets of the size of the data the factor is 1 + 1/H, and with sets of sizes n_h it is 1 + n mean(1/n_h) / H, because the simulated statistic is the plain average over the sets (two sets of 200 and 20000 rows for n = 200 give 1.25, not 1 + n/N = 1.01). The default weight Ω = V⁻¹ is efficient and gives J (χ²(m − k)); another `weight=` gives sandwich standard errors and no J.
- **Against `emm`.** With matching weights the two are asymptotically equivalent; `emm` fits the auxiliary model once, while this re-computes the statistics on every simulated set at every trial value. Simulated sets of the size of the data also carry the small-sample bias of the statistic into the simulation, which reduces it in the estimate (an AR(1) with ρ = 0.95 and n = 100: least squares is biased by −0.042, indirect inference by −0.020 with H = 1 and −0.002 with H = 20 in the median; one long simulated set does not correct it). On the same simulator and the same shocks the two functions are not independent routes to a number: agreement between them does not check the simulator. Use `indirect_inference` when the natural summary is a set of moments or a regression, and `emm` when a likelihood-based auxiliary model fits the data well.
- **Identification**: no rank test here (the Jacobian has no sampling variance to test against). Standard errors are NaN, with a warning, when the Jacobian has deficient rank or a zero column, when m = k and a distance remains, or when starts end at different parameters with a criterion as low. Weak identification is not flagged: it shows as very wide intervals, and the starts may agree (a Jacobian whose smallest direction was 1e-11 of the largest gave estimates of ±20000 with standard errors of 19000 and no warning). Starts near each other miss a second answer far away (ψ and 1/ψ in an MA(1)): bound the parameters. With m − k = 1 every `distance_t` has the same size, √J, and does not say which statistic fails.
- **The statistic and the simulator.** A statistic computed by a numerical optimizer needs a tight tolerance: with a loose one its noise becomes a distance and a wrong derivative, and the function reports NaN with the "a distance remains" warning for a model that is identified. Start the simulator from its stationary distribution or drop the transient, and cut the data the same way. The data must be complete. Exogenous variables can go through `sim_args`, but the variance formula here is the one without them (the case with exogenous variables was not derived or measured).
- **Checks**: `tests/test_estimation_simulated_edges.py` (sets of different sizes against the closed form of a mean, what is accepted as the covariance, the cut of `cov_shocks` by the number of statistics, serially correlated contributions, both sides of the distance cuts); an MA(1) through an AR(3) against classical minimum distance on the closed-form (Yule-Walker) binding function; the exactly identified case; units of the statistics; coverage 0.97 and 0.94 and J size 0.05 in 300 samples of 400 with H = 5.

