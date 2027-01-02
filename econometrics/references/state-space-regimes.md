# State-space models, Kalman filter, pairs and regime switching

Use when parameters change over time (a hedge ratio, a beta, a pass-through coefficient), when a trend or signal must be extracted from noisy data, or when the series alternates between regimes (calm/turbulent markets, expansions/recessions). Code: `scripts/state_space.py` and `scripts/regimes.py`.

## 1. Kalman filter for time-varying coefficients

Model:

```
y_t = a_t + b_t x_t + e_t,              e_t ~ N(0, R)
(a_t, b_t) = (a_{t-1}, b_{t-1}) + w_t,  w_t ~ N(0, Q),  Q = δ/(1−δ)·I
```

δ controls how fast the coefficients can move (δ → 0: constant OLS coefficients; larger δ: faster adaptation and more noise).

```python
from state_space import fit_kalman_regression
kf, par = fit_kalman_regression(log_p_y, log_p_x)     # δ and R by maximum likelihood
kf[["b_pred", "b_filt", "z"]]
```

Outputs:
- `a_pred, b_pred`: coefficients **predicted** for t using data up to t−1 (use these to hedge or forecast at t).
- `a_filt, b_filt`: coefficients **updated** with y_t.
- `e`: one-step prediction error (innovation) y_t − (a_pred + b_pred·x_t); `sqrt_S`: its standard deviation; `z = e / sqrt_S`.

Rules:
- **Signals use the innovation z**, never the residual computed with the filtered coefficients. The filtered residual has been partly absorbed by the update, so it is mechanically shrunk towards zero; z-scores built from it with a rolling mean and std mix scales and inflate backtests. Under a correct model, z ~ N(0,1) and is serially uncorrelated: `fit_kalman_regression` prints its mean and sd as a specification check.
- **Estimate δ and R by maximum likelihood** (prediction-error decomposition) rather than tuning them on backtest P&L, which is overfitting with extra steps.
- Prefer log prices: b_t is then an elasticity, and the spread is a log price ratio.
- For the level or trend of a series, measurement error or missing values, use §1b; for several coefficients that drift with estimated variances, a custom `MLEModel` (statsmodels) evaluated through `kalman_filter`'s log-likelihood and `estimation.mle`.

## 1b. Level, trend, measurement error and missing values (v2.9.0)

Which function:

| Question | Function |
|---|---|
| A coefficient (hedge ratio, beta, pass-through) that drifts over time | `fit_kalman_regression` (§1) |
| The underlying level or trend of a noisy series; how much of each change is noise; a series with gaps | `unobserved_components` |
| How much the level changed between two dates, with an interval (v2.12.41) | `level_change` |
| A system whose matrices are known (theory, a calibration, an exercise, your own model maximized with `estimation.mle`) | `kalman_filter` (states, likelihood), `kalman_steady_state` (long-run uncertainty and gain) |
| How many lags a VAR in the observed variables needs when part of the system is unobserved | `kalman_steady_state(..., var_lags=J)` |

Models (Harvey 1989; Durbin and Koopman 2012), with y_t = level + latent AR + seasonal + regressors + ε_t, where ε_t is the measurement error (the "irregular"):

- **local level**: μ_t = μ_{t−1} + η_t. The signal-to-noise ratio q = σ²_η/σ²_ε says how much of each observed change is noise (q small: the level hardly moves and most jumps are noise).
- **local linear trend**: the level and its slope both move; **local level with drift**: the level moves around a fixed slope; **smooth trend**: only the slope moves; **constant**: a fixed mean (use it with `ar=1` for a stationary hidden AR(1) observed with noise). `stochastic_seasonal=False` fixes the seasonal pattern.

```python
from state_space import unobserved_components, level_change, kalman_steady_state, kalman_filter
uc = unobserved_components(y)                                   # local level; NaN in y are missing values
uc = unobserved_components(y, trend="local linear trend", seasonal=12, exog=dummies)
uc["states"][["level_filtered", "level_filtered_se", "level_smoothed"]]
uc = unobserved_components(y, seasonal=12, stochastic_seasonal=False)
uc["states"][["level_smoothed", "level_smoothed_ci_low", "level_smoothed_ci_high"]].iloc[-1]   # the level now, with an interval
lc = level_change(y, "2024-01", "2024-12", seasonal=12)        # level(end) - level(start): lc["estimate"], lc["ci_low"], lc["ci_high"]
ss = kalman_steady_state(A=0.9, C=0.5, G=1.0, H=1.0, var_lags=20)   # Sigma 0.530899, K 0.312110 (QuantEcon)
```

Rules:
- **Filtered for decisions, smoothed for history.** `level_filtered` at t uses data up to t; `level_smoothed` uses the whole sample and is revised as data arrive. A signal, forecast or backtest built on smoothed states looks ahead (`interpretation-rules.md`, v2.9.0).
- **A variance estimated at zero is a boundary result.** The function flags it and drops its interval. It means "no evidence of variation in this sample", not "fixed": the MLE lands on zero with positive probability even when the variance is small and positive (pile-up). Test it against the nested model with the same n (the finding names it: local level against "constant", the slope of a local linear trend against "local level with drift", its level against "smooth trend", a stochastic seasonal against `stochastic_seasonal=False`) by a parametric bootstrap of the LR from the nested fit; the 50:50 χ² mixture rejects 1.5% to 6.5% of the time at 5% for these pairs. A latent AR whose variance is at zero has an unidentified coefficient: compare by forecasts.
- **The change of the level between two dates comes from `level_change`, not from two smoothed levels and their two standard errors** (v2.12.41). The two levels are correlated given the data, so the variance of their difference is not the sum of the two variances, and the smoother runs at the estimated variances as if they were known. In simulated local levels the 95% interval that treats the most likely ratio of the variances as known held the true change in 50% to 95% of series; that of `level_change`, which averages over that ratio, in 91% to 100% (90% to 100% with a seasonal of period 12). `seasonal=12` fits a fixed seasonal pattern; a stochastic one is refused, because its interval did not pass the measurement. The interval fails when the model does: with an autocorrelated measurement error (an AR(1) of 0.5) it held in 68% to 80% of series, and with a step of the level between the two dates in as few as 66%. So read the innovation checks of `unobserved_components` first, and put a known step in `exog` (the change is then net of it). Report `ci_low` and `ci_high`; `fixed_ratio` is the usual calculation, there for comparison. `information` near 0 (two neighbouring dates of a noisy series) means the data say little about that change, and the interval is close to what the model says of any change over that distance: say so, and do not read its width as evidence of a change or of none. `detectable` is the true change the interval would separate from zero in about two series out of three to four out of five (72% to 79% in the groups measured, less in some designs that the docstring gives; not 80%); it is infinite when the data say nothing of that change. The rows of y are taken as consecutive dates: give every date of the frequency, with NaN where there is no value (a missing label, monthly, quarterly, weekly or yearly periods with one missing and dates that come twice or are out of order are refused; dates or numbers that are not equally spaced, and an index the function does not read as dates, such as dates written as text, get a NOTICE, to pass on: make text dates first, stating the format, and look at the dates read). With a series that has little or no measurement error the interval is 1.1 to 27 times as wide as that of someone who knew it (between neighbouring dates), and the change observed in y is the answer. Only the local level is covered (a slope and a latent AR are refused), and the levels are smoothed: a description of the past (rule above).
- **The bands of the states are too narrow in a short series** (v2.12.41). The `_se` columns of `unobserved_components` come from the smoother run at the estimated variances. In simulated local levels the 95% band of the smoothed level at the last date held the true level in 81% to 88% of series with n = 40, 81% to 93% with n = 80, 89% to 95% with n = 200 and 94% to 96% with n = 500. The function gives a NOTICE when the likelihood has fewer than 100 observations or the variance of a state is at zero or imprecise (with it, 81% to 93%; without it, 93% to 96%): pass it on when a band carries the conclusion. With a seasonal of period 12 in the model the band held in 79% to 94% with the NOTICE and in 93% to 95% without it; models with a slope or a latent AR were not measured. With regressors the coefficients are taken as known too, and the band is too narrow in long series as well: with one regressor that is a random walk it held in 58% to 91% with n = 40 and 80 and in 72% to 93% with n = 200, and other regressors can be far worse (last date): with a step (a dummy of 0 and 1) 45% to 62% with n = 80 and 60% to 70% with n = 200, with one whose mean is 20 times its SD 30% and 46%. The NOTICE always comes (v2.12.42). With `trend="constant"`, no latent AR and no seasonal or a fixed one, take the level and its SE from least squares.
- **For the level at one date, give `level_smoothed_ci_low` and `level_smoothed_ci_high`** (v2.12.42; the local level, alone, with regressors or with `stochastic_seasonal=False`; at the last date it is the interval of the filtered level too). They average over the ratio of the variances as `level_change` does, and held the true level in 91% to 98% of simulated series (36 designs, n of 40 to 200). They fail when the model does: with a measurement error that is an AR(1) of 0.5 they held in 72% to 76%, and with a level that drifts by one SD of the error per date in 49% to 69% (use a model with a slope). Read the innovation checks first, but one that does not reject is no proof: with that AR(1) the WARNING came in 6% to 32% of series (n of 40 to 200). One date at a time, and not for a change: that is `level_change`. Other models have no such columns (`used["level_interval"]` is None): for them the NOTICE on the bands is all there is.
- **One row for each date, with NaN where there is no value** (v2.12.42). `unobserved_components` takes neighbouring rows as neighbouring dates and the season from the position of the row. With a block of 6 or 24 months taken out of 120 and nothing in their place, the 95% band of the smoothed level next to the block held the true level in 67% to 85% of simulated series (92% to 94% with those months as rows with NaN); with a seasonal of period 12 and 6 months out, in 16% to 47% (91% to 92%), and the variance of the level came out 36 times as large. Periods with one missing, dates out of order or repeated and missing labels are refused; dates or numbers not equally spaced and an index that is not dates get a NOTICE, to pass on. With regressors, reindex exog too: where y has no value, what stands in exog (a NaN, a number, a code such as -9999) is not used, and a column that does not move at the other dates is refused. Relay the WARNING that names what the dates with a value do not determine (the level, the slope, the seasonal pattern, a coefficient), and report none of what it names. When a NOTICE says that the standard error of a coefficient in the table is far from its own (the dummy of one date, a step), test that coefficient with the numbers of the NOTICE, not with the p of the table, and say that they take the variances as known. Business days with holidays are legitimate: say that time is counted in rows.
- **Compare models with a different number of diffuse states by forecasts, not by likelihood.** Local level (1 diffuse state) and local linear trend (2) have different `n`; `estimation.lr_test` refuses them, and their "LR" on the Nile is 3.5, 17.3 or −10.3 depending only on the units of y. Compare one-step-ahead forecast errors on the same window.
- **Latent AR plus noise is weakly identified when the AR coefficient is not high** (it is an ARMA(1,1)): the function warns when the AR coefficient and a variance are almost confounded; then do not interpret either.
- **Read the innovation checks**: autocorrelated standardized innovations (the robust Ljung-Box with 24 lags, or twice the seasonal period, at most n/5; since v2.12.19 the warning comes from `diagnostics["ljung_box_robust_p"]`, and the classical `ljung_box_p`, printed next to it, is valid only when the innovations have a constant variance: without autocorrelation it rejected 8% to 55% of simulated series with a changing variance, the robust one 1.5% to 6.8%) mean a missing component (seasonal, slope, AR); a NOTICE that only the classical one rejects points to the variance of the innovations, or to a block of missing dates, before a missing component; on a count with a rare event, an indicator or an intermittent series the robust statistic is under caution (`diagnostics["ljung_box_robust_caution"]`: it rejected up to 96% of such simulated series without autocorrelation), the WARNING then needs both statistics, and the NOTICE of either one alone needs confirmation, not a new component (with real dynamics left out of such series the WARNING came in 54% to 59% of simulations with n = 300 and in 91% to 100% with n = 1000); non-normal ones usually mean outliers or breaks, to be modelled as interventions (`exog` dummies).
- **Scale**: statsmodels' `UnobservedComponents` with its defaults is not scale equivariant (it gives 15078 and 1479 on the Nile and, converted back, 17041 and 10157 on the Nile × 1000, with `converged` True); `unobserved_components` standardizes y internally and uses the exact diffuse initialization. When you call statsmodels directly, divide y by a typical change first.
- **Walk-forward (a signal, a nowcast or a backtest)**: estimate the variances with `unobserved_components` on the data up to each re-estimation date only, then run `kalman_filter` on the data up to t with those variances (local level: `A=1, C=sqrt(σ²_η), G=1, H=sqrt(σ²_ε), P0="diffuse"`); its `filtered` states and `innovations / sqrt(innovation_var)` use only past data. Do not call statsmodels' `UnobservedComponents(...).filter(params)` on the raw series with its defaults: on a log price (daily changes near 0.01) it hits the scale problem above. Review routing round of v2.9.0: an answer did exactly that.
- **The implied VAR**: when only part of the state is observed, y follows a VAR of infinite order with B_j = G(A − KG)^{j−1}K (`interpretation-rules.md`, v2.7.4). `var_lags_to_1pct` says how many lags carry the dynamics; a VAR with fewer lags pushes the rest into its innovations.

## 2. Pairs trading built on the filter

1. **Economic rationale first**: same industry, same risk factors, a reason for the spread to revert.
2. **Cointegration pretest**: `cointegration_pretest(y, x)` runs Engle-Granger in both directions (it is not symmetric) and Johansen; a direction counts only when the AIC and BIC lag choices both reject, and a full Johansen rank gives no verdict. Without cointegration, "mean reversion" in the spread is an assumption. A time-varying hedge ratio can make any spread look stationary in sample; that is precisely why the pretest and out-of-sample evaluation matter.
3. **Mean-reversion speed**: `half_life(spread)` from Δs_t = c + φ s_{t−1}; half-life = −ln2 / ln(1+φ). Half-lives longer than the holding horizon make the strategy impractical. `hurst_exponent` < 0.5 supports mean reversion.
4. **Signals**: `pairs_position(z, entry=2, exit=0.5, stop=4)`; the stop closes positions when the relationship may be breaking.
5. **Returns**: `pairs_returns(y_price, x_price, hedge=kf["b_pred"], position)`: one unit of y against b units of x decided at t, P&L over t+1, divided by gross exposure, with costs on both legs.
6. **Evaluation**: as in `forecasting-backtesting.md` (out of sample, costs, number of variants, Sharpe CI).

If the filter is run on log prices, the hedge in units is b·(P_y/P_x); `pairs_returns` expects the hedge in units of x per unit of y, so convert when needed.

## 3. Markov-switching models (Hamilton, 1989)

```python
from regimes import markov_switching
ms = markov_switching(returns, k_regimes=2)                 # switching mean and variance
ms = markov_switching(gdp_growth, k_regimes=2, order=4)     # Markov-switching AR (business cycle)
```

Reports, with regimes ordered from lowest to highest variance: the mean and variance of each regime, the transition matrix, expected durations 1/(1 − p_ii), and filtered and smoothed probabilities.

- **Filtered** P(s_t | data up to t): usable in real time (signals, risk switches).
- **Smoothed** P(s_t | all data): best for dating past regimes (recessions); uses the future.
- Use `search_reps` (random starting values): the likelihood is multimodal.
- Number of regimes: standard LR tests do not apply (nuisance parameters unidentified under H0). Compare AIC/BIC and check that each regime is economically interpretable and persistent.

## 4. Hidden Markov models and clustering on features

When regimes should depend on several features (returns, realized volatility, drawdown, trend, volume), use `regime_features(prices)` and then:

- `hmm_regimes(X, n_states, train_end)`: Gaussian HMM (hmmlearn) fitted on the training window, with **filtered** probabilities computed by the forward recursion for every date. hmmlearn's `predict`/`predict_proba` use the whole sequence (Viterbi / smoothed), which looks ahead; they are fine for describing the training sample only.
- `kmeans_regimes(X, k, train_end)`: K-means on standardized features. Scaler and centroids are fitted on the training window. Validity: silhouette (no cut-off for "strong": K-means on data without groups averages 0.53 to 0.56 with one feature, 0.31 to 0.35 with two and 0.13 to 0.15 with five when the features are independent and normal, and more when they are correlated or skewed: 0.16 to 0.28 for the six `regime_features` of a random walk. The note the function prints has that reference; a value above it is not evidence of regimes, so compare across k and out of sample; v2.12.15), Davies-Bouldin (lower is better), Calinski-Harabasz. `choose_k` tabulates them for several k.
- K-means ignores time: consecutive days can flip between clusters. HMMs and Markov switching impose persistence through the transition matrix, which is usually what "regime" means.
- Labels are arbitrary between fits; the functions relabel them by increasing volatility (0 = calmest).
- `compare_labels(a, b)`: adjusted Rand index (1 = identical partitions, 0 = chance) and a cross-tab.
- `regime_summary(returns, labels)`: frequency, annualized mean, volatility, Sharpe and average duration per regime. A useful regime split shows clearly different volatility and persistent durations. A regime whose returns do not vary (a constant return, or a constant rate from prices at full double precision) has Sharpe NaN with a warning, and one of a single row NaN with a notice (v2.12.15): report neither as a number. A regime whose SD is a tenth of its mean or less keeps its Sharpe with a notice (a fixed rate from rounded prices looks like this): check it before quoting, and check any Sharpe in the tens by hand, since prices in cents can escape the notice.

Deep-learning embeddings (autoencoders, transformers) before clustering add many parameters and few guarantees; use them only after a Markov-switching or HMM baseline, with the same train/test discipline, and check that they beat it out of sample.

## 5. Pitfalls

- Using smoothed probabilities or full-sample HMM/K-means fits in a backtest.
- Fitting the scaler on the whole sample before splitting.
- Reading "regime 2" as the same regime across different fits.
- Hand-tuning δ, the number of regimes or thresholds on backtest performance.
- A trend or level from a smoother (two-sided filter, smoothed state) used as a trading signal, forecast input or backtest variable.
- Trading a spread without a cointegration rationale, or measuring its z-score with the filtered residual.
