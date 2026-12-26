# Reference for finance_empirics.efficient_frontier with short=True (v2.12.23): minimum-variance weights, the tangency
# portfolio and frontier points with short sales allowed, from R's quadprog::solve.QP with equality constraints only
# (Goldfarb and Idnani 1983). The function computes them by the closed form (Merton 1972) and, since v2.12.23, returns
# each one only with an estimated relative error of 5e-08 or less; this is an independent route to the same numbers.
#
# Runs once, on a machine with R; tests/test_finance_empirics.py reads the .json it writes (committed in output/, with
# the .txt that records the R and quadprog versions). quadprog is GPL (>= 2) and this repository is not: only the
# numbers it returns go to the output, no code or text of the package.
# Data: written here, no file. The six assets of frontier_v21222_reference.R, in annual units and in daily units
# (everything divided by 252). Frontier targets: five, equally spaced from min(smallest mean, GMV return) to 1.5 times
# max(largest mean, GMV return), which is the grid of the function.
#
# Run from the repository root:
#     Rscript tools/r_reference/frontier_v21223_reference.R
# Packages (installed from CRAN into R_LIBS_USER if missing): quadprog, jsonlite.
# Output: tools/r_reference/output/frontier_v21223_reference.txt (everything printed) and .json (the numbers).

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
sink(file.path(here, "output", "frontier_v21223_reference.txt"), split = TRUE)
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

gmv <- function(S) {
  k <- nrow(S)
  solve.QP(2 * S, rep(0, k), cbind(rep(1, k)), 1, meq = 1)$solution
}
point <- function(S, mu, target) {
  k <- nrow(S)
  solve.QP(2 * S, rep(0, k), cbind(rep(1, k), mu), c(1, target), meq = 2)$solution
}
tangency <- function(S, mu, rf) {
  k <- nrow(S)
  y <- solve.QP(2 * S, rep(0, k), cbind(mu - rf), 1, meq = 1)$solution
  y / sum(y)
}
vol <- function(S, w) sqrt(drop(t(w) %*% S %*% w))

out <- list(sd = sd, corr = C, mu_annual = mu_annual, rf_annual = rf_annual)
options(digits = 15)
for (unit in c("annual", "daily")) {
  f <- if (unit == "annual") 1 else 1 / 252
  S <- S_annual * f
  mu <- mu_annual * f
  rf <- rf_annual * f
  wg <- gmv(S)
  rg <- sum(wg * mu)
  wt <- tangency(S, mu, rf)
  targets <- seq(min(min(mu), rg), 1.5 * max(max(mu), rg), length.out = 5)
  pts <- lapply(targets, function(t) point(S, mu, t))
  cat("==", unit, "units (inputs times", format(f, digits = 17), ")\n")
  cat("GMV weights:", format(wg, digits = 15), "| return", format(rg, digits = 15), "| volatility", format(vol(S, wg), digits = 15), "\n")
  cat("tangency weights (rf", format(rf, digits = 15), "):", format(wt, digits = 15), "| sum of the weights before scaling > 0\n")
  for (i in seq_along(targets))
    cat("frontier point, target", format(targets[i], digits = 15), ": volatility", format(vol(S, pts[[i]]), digits = 15),
        "| weights", format(pts[[i]], digits = 15), "\n")
  cat("\n")
  out[[unit]] <- list(scale = f, gmv = wg, gmv_return = rg, gmv_volatility = vol(S, wg), tangency = wt,
                      targets = targets, point_volatility = sapply(pts, function(w) vol(S, w)), points = pts)
}
sink()
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "output", "frontier_v21223_reference.json"))
