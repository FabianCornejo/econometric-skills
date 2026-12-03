# v2.11.0: reference values for bayes.beta_binomial and bayes.normal_mean (tests/test_bayes.py), base R only.
# Beta posteriors Beta(a + k, b + n - k) (Gelman et al., Bayesian Data Analysis, 3rd ed., section 2.4): quantiles
# and tails by R's qbeta/pbeta (Rmath, not scipy/boost); beta-binomial predictive written with choose() and beta();
# the reference prior's credible interval has the numbers of the t interval: R's t.test on the same 17 values
# (numpy default_rng(8).lognormal(1, 0.6, 17), printed with repr).
# Run from the repository root:  Rscript tools/r_reference/bayes_v2110_reference.R
options(digits = 17)
cases <- data.frame(k = c(12, 3, 0, 40, 7), n = c(200, 10, 25, 40, 13),
                    a = c(2, 1, 0.5, 3, 10), b = c(50, 1, 0.5, 2, 4))
cat("R", R.version$major, R.version$minor, "\n")
cat("case,k,n,a,b,q025,q975,sf030,mean\n")
for (i in seq_len(nrow(cases))) {
  with(cases[i, ], {
    ap <- a + k; bp <- b + n - k
    cat(sprintf("beta,%g,%g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", k, n, a, b, qbeta(0.025, ap, bp),
                qbeta(0.975, ap, bp), pbeta(0.3, ap, bp, lower.tail = FALSE), ap / (ap + bp)))
  })
}
# predictive: 12 of 200 with Beta(2, 50), 40 new trials
ap <- 14; bp <- 238; m <- 40
for (j in c(0, 2, 7)) cat(sprintf("pred,%g,%.17g\n", j, choose(m, j) * beta(j + ap, m - j + bp) / beta(ap, bp)))
# one-sided bound with k = 0, uniform prior, n = 30
cat(sprintf("onesided,0,30,%.17g\n", qbeta(0.95, 1, 31)))
x <- c(0.9579498614248851,1.2189798544753419,1.2012179193157018,2.2012595543365263,0.6787184116530325,2.427013968892979,1.5306040526492326,4.646713107050218,4.8264361711227854,6.267358271072212,4.308035793436732,2.6331533825928486,4.553409956978753,6.707918497418691,1.836466380736693,3.9204666398596872,2.6495656035524147)
tt <- t.test(x, conf.level = 0.95)
cat(sprintf("ttest,%d,%.17g,%.17g,%.17g\n", length(x), mean(x), tt$conf.int[1], tt$conf.int[2]))
