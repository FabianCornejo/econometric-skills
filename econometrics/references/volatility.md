# Volatility (GARCH family)

Use for asset returns, exchange rates, market interest rates or any series whose variance changes over time in *clusters*.

## 1. Stylized facts of returns (check before modeling)

1. E(r_t\|past) ≈ 0: returns nearly unpredictable in the mean (martingale difference; weak-form market efficiency).
2. But E(r_t) > 0 over the long run (risk premium).
3. **Fat tails**: kurtosis > 3 (often 7 to 15 for emerging-market stocks).
4. **Volatility clustering**: squared returns are autocorrelated.
5. Higher variance after weekends/holidays.
6. Higher intraday volatility at the open and the close.
7. **Leverage effect**: declines raise volatility more than rises.

Procedure: the price level looks trending → ACF of Δln p shows no structure (ARIMA(0,1,0)) → ACF of r² shows structure → model the variance.

## 2. Preparation
- Log returns in %: `r = 100 * np.log(p).diff().dropna()` (the scale helps `arch`'s optimizer). Use prices adjusted for dividends and splits.
- ARCH-effect test: `het_arch(r - r.mean(), nlags=10)` (H0: no ARCH) and Ljung-Box on r². With no ARCH effect, constant variance is enough.

## 3. Specify and estimate

```python
from arch import arch_model
m = arch_model(r, mean="Constant", vol="GARCH", p=1, o=0, q=1, dist="t")
res = m.fit(disp="off")
print(res.summary())
```

| Model | `arch_model` | When |
|---|---|---|
| GARCH(1,1) | `vol="GARCH", p=1, q=1` | Starting point; usually enough (pure ARCH would need many lags) |
| GJR/TARCH | `vol="GARCH", p=1, o=1, q=1` | Leverage effect (dummy for negative shocks) |
| EGARCH | `vol="EGARCH", p=1, o=1, q=1` | Asymmetry in log-variance, no positivity constraints; significant γ = leverage |
| AR mean / with regressors | `mean="AR", lags=1` or `mean="ARX", x=...` | Autocorrelation or day-of-week effect in the mean |
| Distribution | `dist="normal" / "t" / "skewt" / "ged"` | Compare by AIC/BIC; `t` usually beats the normal |

`arch` does not accept regressors in the variance equation; `volatility.garch_fit(r, "garch" | "gjr", variance_dummies=D)` estimates GARCH/GJR with regressors in the variance (day of week, post-holiday, an event) by its own likelihood with Bollerslev-Wooldridge SEs; without regressors it reproduces `arch` (parameters within 0.002, SEs within 3%).

`volatility.stylized_facts(r)` checks the facts of section 1 (Jarque-Bera, Ljung-Box on r in its classical form and, since v2.12.2, in a form robust to volatility clustering that decides the reading (`ljung_box_robust`), Ljung-Box on r², ARCH-LM, the correlations of returns with later squared returns with standard errors robust to volatility clustering and, since v2.12.1, a one-sided joint test of them: `leverage_test`, `leverage_reading`; a rejection is a negative correlation, which skewed returns with a symmetric GARCH also produce, so asymmetry is confirmed with the tests below); `volatility.garch_fit(r, vol)` reports persistence, half-life, the unconditional variance, Ljung-Box on z and z², the Engle-Ng sign-bias tests (`sign_bias_test`) and AIC/BIC, and warns on persistence ≥ 0.99. For a symmetric GARCH it also fits the GJR(1,1,1) with the same mean and distribution and reports the LR test of γ = 0 (`asymmetry_lr`); a rejection is flagged as omitted asymmetry. `volatility.news_impact(fit)` (v2.12.2) takes a `garch_fit` result and gives the next period's variance after a fall and after a rise of 1, 2 and 3 standard deviations, their ratio with a confidence interval and the test that it is 1.

**Autocorrelation of returns under volatility clustering (v2.12.2).** The classical Ljung-Box gives each sample autocorrelation the variance 1/n, which holds for independent data. With volatility clustering the variance is E[r²_t r²_{t−k}]/σ⁴, larger, so the test rejects without any autocorrelation: 20% to 97% of samples of 500 to 5000 from GARCH and stochastic volatility models, more as n grows. The robust row of `stylized_facts` divides each autocovariance by a standard error computed from the products (r_t − r̄)(r_{t−k} − r̄) themselves (Dalla, Giraitis and Phillips 2022; the idea of Diebold 1986 and Lobato, Nankervis and Savin 2001) and rejected 3.3% to 7.8% in the same designs. Read the returns from that row; the classical one stays for comparison with other software. The robust test fails in turn with very skewed series and with series that are mostly exact zeros: it rejected up to 100% of independent samples. When skewness²/√n is above 0.15 or more than 75% of the values are zero (`ljung_box_robust["caution"]`), the reading of a rejection carries a caution: the rejection needs confirmation. The caution never sends to the classical row (one extreme return trips it and hides the clustering from the tests on r², where the classical row is the wrong one), and a robust test that does not reject stands. On the standardized residuals of a fitted model (`garch_fit`'s Ljung-Box on z) the classical test is the right one.

**Testing for ARCH effects against a GARCH (v2.7.5).** Under constant volatility α = 0 lies on the boundary and β is not identified, so an LR or J test of the GARCH against constant variance does not have the χ² distribution: read its χ² p-value as approximate, prefer the ARCH-LM test (`stylized_facts`) for the presence of ARCH, and use a parametric bootstrap from the constant-variance model when the conclusion depends on the LR (`interpretation-rules.md`, v2.7.5). Since v2.12.9 the LR is 2 (`llf` - `const_llf`) of one `garch_fit` result (`const_llf` is the constant-variance model with the same mean and errors), and `garch_fit` warns when its fit is below that model (`interpretation-rules.md`, v2.12.9). `estimation.lr_test` (with `boundary=True` for one restriction on the edge) takes only `mle` results and refuses a `garch_fit` result (v2.12.17): it is for likelihoods written with `estimation.mle`, not for this test, where β is not identified under the null and the 50:50 mixture does not apply; compute 2 (`llf` − `const_llf`) and read it with the parametric bootstrap above.

**A flat likelihood in ν moves the LR between machines (v2.12.17).** With innovations close to normal and t errors, ν̂ goes to the hundreds and the likelihood is flat in it, so the optimizer stops at slightly different points on another platform or `arch` version, and every LR built from the fit moves with it: the asymmetry LR of one series was 0.15 on x and 0.41 on (x/100)·100, which differ by 4e-16 (ν 106 to 121, arch 7.2; v2.12.4), and the LR against constant variance was 0.73 on one machine and 0.34 on another (ν of 130 to 175, bootstrap p 0.60 against 0.71; v2.12.8), with the same conclusion. Read the conclusion and the order of magnitude, not the second decimal.

**Names**: GJR-GARCH is the threshold GARCH in the variance; Zakoian's TGARCH models the conditional SD; EGARCH (Nelson) models the log-variance. Calling EGARCH a TGARCH is wrong.

Diagnostics:
- Persistence α + β (+ κγ in GJR) < 1; close to 1 = very persistent shocks. Half-life = ln 0.5 / ln(persistence). κ = E[z²·1(z<0)] is the share of the squared standardized shocks that are negative: 1/2 for any symmetric distribution (normal, t, GED), so the familiar γ/2; for Hansen's skewed t (`dist="skewt"`) it depends on η and λ (κ > 1/2 with left skew, λ < 0), and `garch_fit` computes it from the fitted distribution (`neg_weight`). arch's own stationarity constraint during estimation still uses γ/2.
- **Units (v2.12.4).** `garch_fit` takes returns in decimals or in percent: when the SD of r is outside [1, 10) it fits c·r (c the power of ten that puts it there), says so in a warning, and reports every number in the units of r (μ ÷ c, ω and the variances ÷ c², the EGARCH ω shifted by −2·ln c·(1 − β), the log-likelihood + n·ln c; `scale` in the result). arch's optimiser with t errors fails far from unit scale: with returns in decimals the fit matched the fit in percent in 2% to 42% of series before v2.12.4. `news_impact` computes in the fitted unit, and `risk.var_garch` with `scale=None` (the default since v2.12.4; it was 100) chooses its scale the same way.
- **Persistence near 1 is not a break.** Strong clustering with no break gives a persistence above 0.99 in 11% to 34% of samples of a GARCH-t of persistence 0.98 or 0.99; the skill has no tested test for a break in the variance, so a break is a possible reason to name, not a finding, and a difference between subsample estimates is not a test of one either (the warnings of `garch_fit` say this).
- Report the uncertainty of the persistence: `garch_fit` gives `persistence_se` (delta method with the parameter covariance; with the skewed t the gradient includes η and λ) and `persistence_ci` at level 1 − alpha. A CI that reaches 1 means an integrated variance is not ruled out and the half-life is imprecise; `garch_fit` warns. The half-life comes with `half_life_ci` (v2.5.0), mapped from the limits of `persistence_ci` in the same order (a higher persistence gives a longer half-life), with an infinite upper limit when the persistence CI reaches 1. Do not compare the persistence of an EGARCH (β, in the log-variance) with that of a GARCH or GJR (in the variance), nor their half-lives: they are different quantities.
- Standardized residuals (`res.std_resid`): no autocorrelation in them or their squares; distribution consistent with the chosen one.
- Omitted asymmetry: the LR of the GJR against the GARCH (χ²(1): γ can be negative, so γ = 0 is interior while α > 0; with α̂ near zero the χ²(1) is conservative; like any LR it assumes the chosen error distribution) is the primary test; the GJR is searched from two starts (since v2.12.2, also from the GARCH estimates with γ = 0), and if it still does not reach the GARCH's likelihood `garch_fit` says so. "Like any LR it assumes the chosen error distribution" has a measured consequence: with skewed innovations (skewness −1) and symmetric errors, γ absorbs part of the skewness and the LR rejected 6%, 8% and 14% at 5% in symmetric GARCH samples of 500, 2000 and 5000; with `dist="skewt"` it rejected 7%, 5% and 5% at the same power. `garch_fit` warns when the standardized residuals are skewed under symmetric errors (`std_resid_skew`): refit with `dist="skewt"` before reading `asymmetry_lr` or γ. One extreme return is another way to a false rejection (v2.12.3): a single fall of 10 to 20 SDs made the LR reject in 19% to 64% of symmetric samples, with γ̂ < 0 (a single rise does the same with γ̂ > 0); when the LR rejects, `garch_fit` computes it again with the return of the largest |standardized residual| set to the sample mean (`asymmetry_lr["without_largest"]`) and warns when the rejection rests on that observation: then look at the date, and do not read the LR or γ as evidence of asymmetry. Until v2.12.15 the check was of one observation: with two or three extreme returns the LR rejected without the warning in 25% to 48% of symmetric samples. Since v2.12.16, while the LR rejects it is computed again without the 2 and then the 3 largest (`asymmetry_lr["without_largest_k"]`), and the warning says on how many observations the rejection rests (with 2 or 3 falls planted, a rejection without a warning was left in 0% to 6.7% of series). Look at the extreme returns even when no warning comes, and in a short sample do not read the warning as proof of symmetry (with a real asymmetry it came in 14 of 51 rejections with n 500); and an extreme return can hide a real asymmetry (with γ = 0.10 and one fall the LR went from 88% to 35% to 48% of rejections), which the check does not see. The Engle-Ng sign-bias tests are a complement: with fat-tailed returns they have little power (on the Ibovespa 2010–2026 the joint p was 0.77 while the LR was 31.5, p = 2e-8; in simulations with t(5) errors and γ = 0.08 the LR rejected in every sample and the sign-bias tests in about one in ten). A sign-bias test that does not reject does not show symmetry. `sign_bias_test` is for the standardized residuals of a fitted model: on returns that were only demeaned and scaled, the size terms pick up the volatility clustering and the joint test rejected 53% to 100% of symmetric GARCH samples; since v2.12.2 it warns when z² is autocorrelated and does not read the verdict, and its verdict comes from the joint test alone (the three t-ratios describe, unadjusted for being three).
- News impact: `news_impact(fit)` reports the ratio of the next variance after a fall to that after a rise of the same size, with its interval (delta method on the log ratio). For a symmetric GARCH the ratio is 1 by construction; for an EGARCH it is exp(−2γk), and its default start is the variance at the mean log-variance (below the unconditional variance). The rows are not separate tests: each tests γ = 0, so decide by `asymmetry_lr`. Quote the interval with the ratio, and name the starting variance (`at`: unconditional by default).

## 4. Forecasting and risk

```python
f = res.forecast(horizon=10, reindex=False)
vol = np.sqrt(f.variance.values[-1])           # % per period
vol_annual = vol * np.sqrt(252)                 # daily → annual
nu = res.params["nu"]
q01 = res.model.distribution.ppf(0.01, [nu])    # quantile of the standardized t
var_99 = -(res.params["mu"] + vol[0] * q01)     # 1-day 99% VaR, in %
```

VaR backtesting: share of violations ≈ 1% (Kupiec) and violations not clustered (Christoffersen). Evaluate volatility forecasts against realized volatility (QLIKE loss).

For rolling out-of-sample VaR/ES (GARCH refit every k days, EWMA, filtered historical simulation) and the backtests themselves, use `scripts/risk.py` and `risk-var.md`.

**EWMA (RiskMetrics)** is the restricted IGARCH(1,1) σ²_t = λσ²_{t−1} + (1−λ)r²_{t−1} with ω = 0 and λ fixed (0.94 daily): no mean reversion of volatility, so long-horizon forecasts stay flat at today's level. `risk.ewma_volatility` seeds it with an initial window only, never with the full-sample variance.

## 5. Limitations
- ARCH models are **backward looking**: they react after the shock has happened. In professional risk management, implied volatility from derivatives (forward looking), Monte Carlo simulation and historical bootstrap have replaced much of the GARCH use.
- Very sensitive to the assumed error distribution.
- Need many observations (> 500 daily, ideally).
- A break in the variance can push the estimated persistence up, and strong clustering with no break gives a persistence near 1 too (measured, v2.12.4): estimates on subsamples can be reported, but a difference between them is not a test of a break (v2.12.4).
- Modeling prices instead of returns is a conceptual error.
