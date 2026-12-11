# Reference for v2.12.6 (inference under serial dependence in backtest and dependence):
#  - the long-run variance with Andrews-Monahan prewhitening: sandwich::lrvar(type = "Andrews", prewhite = TRUE,
#    adjust = FALSE, kernel = "Bartlett"), with bwAndrews and the prewhitening AR(1) coefficient;
#  - the t of the mean and the SE of the annualized Sharpe ratio (influence function psi) with the i.i.d.
#    variance inflated by max(1, LRV / gamma0), written here from the formulas, not from the skill's code;
#  - Kendall's tau-b, its i.i.d. p (cor.test) and the p with the z divided by sqrt(max(1, LRV(a) / gamma0(a))),
#    a = (2 rank(x)/(n + 1) - 1)(2 rank(y)/(n + 1) - 1);
#  - the Politis-White block length of the stationary bootstrap: np::b.star (with the Patton, Politis and White
#    2009 correction).
# sandwich (GPL-2 | GPL-3) and np (GPL) are not shipped: only numbers go to the output.
# Data: tests/data/dependence_v2126.csv, built by tools/r_reference/make_dependence_v2126_data.py.
#
# Run from the repository root:
#     Rscript tools/r_reference/dependence_v2126_reference.R
# Packages (installed from CRAN into R_LIBS_USER if missing): sandwich, np, jsonlite.
# Output: tools/r_reference/output/dependence_v2126_reference.txt (everything printed) and .json (the numbers).

pkgs <- c("sandwich", "np", "jsonlite")
user_lib <- Sys.getenv("R_LIBS_USER")
dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(user_lib, .libPaths()))
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE))
  install.packages(p, lib = user_lib, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages({
  library(sandwich)
  library(jsonlite)
})
options(np.messages = FALSE)

here <- "tools/r_reference"
dir.create(file.path(here, "output"), showWarnings = FALSE)
txt <- file.path(here, "output", "dependence_v2126_reference.txt")
sink(txt, split = TRUE)
cat("R:", R.version.string, "\n")
for (p in pkgs) cat(p, ":", as.character(packageVersion(p)), "\n")
cat("data MD5:", unname(tools::md5sum("tests/data/dependence_v2126.csv")), "\n")

dat <- read.csv("tests/data/dependence_v2126.csv")
LRV <- function(u) {
  n <- length(u)
  as.numeric(lrvar(u, type = "Andrews", prewhite = TRUE, adjust = FALSE, kernel = "Bartlett")) * n
}
prew_rho <- function(u) {
  c <- u - mean(u)
  as.numeric(ar(c, order.max = 1, aic = FALSE, demean = FALSE, method = "ols")$ar)
}
bw <- function(u) as.numeric(bwAndrews(lm(u ~ 1), kernel = "Bartlett", prewhite = 1))
out <- list()
for (s in c("S1", "S2", "S3", "S4", "S5", "S6", "S7")) {
  x <- dat$x[dat$set == s]
  n <- length(x)
  m <- mean(x)
  g0 <- mean((x - m)^2)
  L <- LRV(x)
  t_stat <- m / sqrt(var(x) * max(1, L / g0) / n)
  sd0 <- sqrt(g0)
  sr <- m / sd0
  psi <- ((x - m) - sr / 2 * ((x - m)^2 / sd0 - sd0)) / sd0
  Lp <- LRV(psi)
  gp <- mean((psi - mean(psi))^2)
  se_ann <- sqrt(252) * sqrt(max(gp, Lp) / n)
  bs <- np::b.star(x, round = FALSE)
  out[[s]] <- list(n = n, lrv = L, rho = prew_rho(x), bandwidth = bw(x), t = t_stat, lrv_psi = Lp,
                   se_ann = se_ann, sharpe_ann = m / sd(x) * sqrt(252), bstar_sb = as.numeric(bs[1, "BstarSB"]))
  cat(sprintf("\n%s n %d  LRV %.12g  rho %.12g  bw %.12g  t %.12g  LRV(psi) %.12g  SE %.12g  b* SB %.12g\n",
              s, n, L, out[[s]]$rho, out[[s]]$bandwidth, t_stat, Lp, se_ann, out[[s]]$bstar_sb))
}
for (s in c("K1", "K2", "K3", "K4")) {
  x <- dat$x[dat$set == s]
  y <- dat$y[dat$set == s]
  n <- length(x)
  ct <- cor.test(x, y, method = "kendall")
  p0 <- ct$p.value
  a <- (2 * rank(x) / (n + 1) - 1) * (2 * rank(y) / (n + 1) - 1)
  La <- LRV(a)
  ratio <- La / mean((a - mean(a))^2)
  z <- qnorm(p0 / 2, lower.tail = FALSE)
  p <- if (ratio > 1) 2 * pnorm(z / sqrt(ratio), lower.tail = FALSE) else p0
  out[[s]] <- list(n = n, tau = as.numeric(ct$estimate), p_iid = p0, lrv_a = La, ratio = ratio, p = p)
  cat(sprintf("\n%s n %d  tau %.12g  p iid %.12g  LRV(a) %.12g  ratio %.12g  p %.12g\n",
              s, n, out[[s]]$tau, p0, La, ratio, p))
}
sink()
write_json(out, file.path(here, "output", "dependence_v2126_reference.json"), digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
