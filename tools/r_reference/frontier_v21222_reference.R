# Reference for finance_empirics.efficient_frontier with short=False (v2.12.22): long-only minimum-variance weights,
# frontier points and the tangency portfolio from R's quadprog::solve.QP (Goldfarb and Idnani 1983, dual active set).
#
# Runs once, on a machine with R; tests/test_finance_empirics.py reads the .json it writes (committed in output/, with
# the .txt that records the R and quadprog versions). quadprog is GPL (>= 2) and this repository is MIT: only the
# numbers it returns go to the output, no code or text of the package.
# Data: written here, no file. Six assets, annual units; the same problem in daily units (everything divided by 252).
#
# Two routes for the tangency portfolio:
#   "tangency_qp":   min y'Sy  subject to (mu - rf)'y = 1, y >= 0;  w = y / sum(y)        (one quadratic programme)
#   "tangency_scan": the frontier point that maximises (target - rf) / volatility, found by optimize() over the target
#                    return, each point being a quadratic programme with the return constraint (no change of variable).
#
# Run from the repository root:
#     Rscript tools/r_reference/frontier_v21222_reference.R
# Packages (installed from CRAN into R_LIBS_USER if missing): quadprog, jsonlite.
# Output: tools/r_reference/output/frontier_v21222_reference.txt (everything printed) and .json (the numbers).

pkgs <- c("quadprog", "jsonlite")
user_lib <- Sys.getenv("R_LIBS_USER")
dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(user_lib, .libPaths()))
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE))
  install.packages(p, lib = user_lib, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages({
  library(quadprog)
  library(jsonlite)
})

here <- "tools/r_reference"
args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1) here <- args[1]
dir.create(file.path(here, "output"), recursive = TRUE, showWarnings = FALSE)
sink(file.path(here, "output", "frontier_v21222_reference.txt"), split = TRUE)
cat(R.version.string, "\n")
cat("quadprog", as.character(packageVersion("quadprog")), "\n\n")

sd <- c(0.12, 0.18, 0.25, 0.30, 0.15, 0.22)
C <- matrix(c(1.00, 0.85, 0.30, 0.20, 0.90, 0.40,
              0.85, 1.00, 0.35, 0.25, 0.80, 0.45,
              0.30, 0.35, 1.00, 0.60, 0.25, 0.70,
              0.20, 0.25, 0.60, 1.00, 0.15, 0.55,
              0.90, 0.80, 0.25, 0.15, 1.00, 0.35,
              0.40, 0.45, 0.70, 0.55, 0.35, 1.00), 6, 6, byrow = TRUE)
S_annual <- outer(sd, sd) * C
mu_annual <- c(0.05, 0.07, 0.11, 0.13, 0.04, 0.09)
rf_annual <- 0.03
targets_annual <- c(0.06, 0.075, 0.095, 0.11, 0.13)

gmv <- function(S) {
  k <- nrow(S)
  solve.QP(2 * S, rep(0, k), cbind(rep(1, k), diag(k)), c(1, rep(0, k)), meq = 1)$solution
}
point <- function(S, mu, target) {
  k <- nrow(S)
  solve.QP(2 * S, rep(0, k), cbind(rep(1, k), mu, diag(k)), c(1, target, rep(0, k)), meq = 2)$solution
}
tangency_qp <- function(S, mu, rf) {
  k <- nrow(S)
  y <- solve.QP(2 * S, rep(0, k), cbind(mu - rf, diag(k)), c(1, rep(0, k)), meq = 1)$solution
  y / sum(y)
}
tangency_scan <- function(S, mu, rf) {
  sharpe <- function(target) {
    w <- point(S, mu, target)
    (target - rf) / sqrt(drop(t(w) %*% S %*% w))
  }
  lo <- sum(gmv(S) * mu)
  # two passes of optimize(): the second on a bracket around the first optimum
  o1 <- optimize(sharpe, c(lo, max(mu)), maximum = TRUE, tol = 1e-12 * max(mu))
  width <- 1e-3 * (max(mu) - lo)
  o2 <- optimize(sharpe, c(max(lo, o1$maximum - width), min(max(mu), o1$maximum + width)), maximum = TRUE,
                 tol = 1e-14 * max(mu))
  list(w = point(S, mu, o2$maximum), target = o2$maximum, sharpe = o2$objective)
}

out <- list(sd = sd, corr = C, mu_annual = mu_annual, rf_annual = rf_annual, targets_annual = targets_annual)
options(digits = 15)
for (unit in c("annual", "daily")) {
  f <- if (unit == "annual") 1 else 1 / 252
  S <- S_annual * f; mu <- mu_annual * f; rf <- rf_annual * f
  cat("==== units:", unit, " (S, mu and rf multiplied by", f, ")\n")
  wg <- gmv(S)
  cat("GMV weights:\n"); print(wg)
  wq <- tangency_qp(S, mu, rf)
  cat("tangency weights (one QP):\n"); print(wq)
  ts <- tangency_scan(S, mu, rf)
  cat("tangency weights (scan of the frontier): target", ts$target, " Sharpe", ts$sharpe, "\n"); print(ts$w)
  cat("largest difference between the two tangency routes:", max(abs(wq - ts$w)), "\n")
  # solve.QP can refuse a feasible programme in small units ("constraints are inconsistent"): the refusal is
  # printed and the point is left as NA, not hidden
  pts <- lapply(targets_annual * f, function(tg) tryCatch(point(S, mu, tg), error = function(e) {
    cat("solve.QP refused the frontier point with target", tg, ":", conditionMessage(e), "\n")
    rep(NA_real_, nrow(S))
  }))
  for (i in seq_along(pts)) {
    cat("frontier point, target", targets_annual[i] * f, ": volatility", sqrt(drop(t(pts[[i]]) %*% S %*% pts[[i]])), "\n")
    print(pts[[i]])
  }
  out[[unit]] <- list(scale = f, gmv = wg, tangency_qp = wq, tangency_scan = ts$w, tangency_scan_target = ts$target,
                      tangency_scan_sharpe = ts$sharpe, points = pts,
                      points_vol = sapply(pts, function(w) sqrt(drop(t(w) %*% S %*% w))))
  cat("\n")
}
cat("largest difference, annual against daily units: GMV", max(abs(out$annual$gmv - out$daily$gmv)),
    " tangency (QP)", max(abs(out$annual$tangency_qp - out$daily$tangency_qp)), "\n")
sink()
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "output", "frontier_v21222_reference.json"))
