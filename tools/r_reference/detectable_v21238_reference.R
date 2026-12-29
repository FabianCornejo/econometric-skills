# Reference for inference.detectable_effect (v2.12.38): the smallest true effect, in standard errors, that a two-sided
# one-sample t test detects with a given power, from R's stats::power.t.test(strict = TRUE), which solves the power
# equation of the noncentral t (both tails) for delta. With sd = 1 and n observations the standard error of the mean
# is 1 / sqrt(n) and the test has n - 1 degrees of freedom, so delta * sqrt(n) is the effect in standard errors. The
# function computes the same quantity by another route (one integral against the normal density, no noncentral t).
#
# Runs once, on a machine with R; tests/test_inference.py reads the .json it writes (committed in output/, with the
# .txt that records the R version). Base R only: no package is installed, no data file is read.
# A cell where R warns (the noncentral t loses precision for a large noncentrality) or fails is written with
# "ok": false and its message, and is not used by the test.
#
# Run from the repository root:
#     Rscript tools/r_reference/detectable_v21238_reference.R
# Output: tools/r_reference/output/detectable_v21238_reference.txt (everything printed) and .json (the numbers).

here <- "tools/r_reference"
args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1) here <- args[1]
dir.create(file.path(here, "output"), recursive = TRUE, showWarnings = FALSE)
sink(file.path(here, "output", "detectable_v21238_reference.txt"), split = TRUE)
cat(R.version.string, "\n\n")

rows <- character(0)
for (n in c(2, 3, 4, 6, 11, 31, 60, 1001)) for (sig in c(0.001, 0.01, 0.05, 0.2)) for (pw in c(0.5, 0.8, 0.9, 0.999)) {
  msg <- ""
  val <- tryCatch(withCallingHandlers(
    power.t.test(n = n, sd = 1, sig.level = sig, power = pw, type = "one.sample", alternative = "two.sided",
                 strict = TRUE, tol = 1e-13)$delta * sqrt(n),
    warning = function(w) { msg <<- conditionMessage(w); invokeRestart("muffleWarning") }),
    error = function(e) { msg <<- conditionMessage(e); NA_real_ })
  ok <- is.finite(val) && msg == ""
  cat(sprintf("df %4d  alpha %.3f  power %.3f  effect in SE %s  %s\n", n - 1, sig, pw,
              ifelse(is.finite(val), sprintf("%.15g", val), "NA"), msg))
  rows <- c(rows, sprintf('  {"df": %d, "alpha": %.3f, "power": %.3f, "effect_in_se": %s, "ok": %s, "message": "%s"}',
                          n - 1, sig, pw, ifelse(is.finite(val), sprintf("%.17g", val), "null"),
                          ifelse(ok, "true", "false"), gsub('"', "'", msg)))
}
sink()
writeLines(c("{", sprintf(' "r": "%s",', R.version.string),
             ' "call": "power.t.test(n, sd = 1, sig.level, power, type = one.sample, alternative = two.sided, strict = TRUE, tol = 1e-13)$delta * sqrt(n)",',
             ' "cells": [', paste(rows, collapse = ",\n"), " ]", "}"),
           file.path(here, "output", "detectable_v21238_reference.json"), useBytes = TRUE)
