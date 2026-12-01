# Reference numbers for v2.10.0 (did_sensitivity.honest_did and causal.att_gt(base_period="universal")).
#
# Runs once, on a machine with R; the numbers it writes are fixed in tests/test_did_sensitivity.py with this file as
# their origin. Run from the repository root:
#     Rscript tools/r_reference/honestdid_v2100_reference.R
#
# Sources and licences (rule T7 of the project):
#   - HonestDiD (Rambachan & Roth), MIT. Version recorded in the output; v2.10.0 was written against 0.2.8.
#   - did (Callaway & Sant'Anna), GPL-2: only run here, its numbers are recorded; no code is copied.
#   - Medicaid example of the HonestDiD README: ehec_data.dta from Mixtape-Sessions/Advanced-DID, which has no
#     licence file. The data are downloaded here from a URL pinned to a commit, checked by SHA-256, and NOT written
#     to the repository: only the event-study coefficients, their covariance and the results are exported.
#   - tests/data/did_v250_panel.csv: the skill's own synthetic panel (committed in v2.5.0).
#
# Output: tools/r_reference/output/honestdid_v2100_reference.txt (everything printed) and .json (the numbers).

pkgs <- c("HonestDiD", "fixest", "haven", "did", "jsonlite", "dplyr")
user_lib <- Sys.getenv("R_LIBS_USER")
dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(user_lib, .libPaths()))
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE))
  install.packages(p, lib = user_lib, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages({
  library(HonestDiD); library(fixest); library(haven); library(did); library(jsonlite); library(dplyr)
})

here <- "tools/r_reference"
dir.create(file.path(here, "output"), showWarnings = FALSE)
txt <- file.path(here, "output", "honestdid_v2100_reference.txt")
sink(txt, split = TRUE)
options(digits = 15)

cat("R:", R.version.string, "\n")
for (p in c(pkgs, "CVXR")) cat(p, tryCatch(as.character(packageVersion(p)), error = function(e) "absent"), "\n")
out <- list(R = R.version.string,
            versions = lapply(setNames(c(pkgs, "CVXR"), c(pkgs, "CVXR")),
                              function(p) tryCatch(as.character(packageVersion(p)), error = function(e) NA)))

tbl <- function(x) { x <- as.data.frame(x); for (k in names(x)) if (is.factor(x[[k]])) x[[k]] <- as.character(x[[k]]); x }
show <- function(x) tryCatch(print(as.data.frame(x), digits = 12), error = function(e) print(x))

# ---------------------------------------------------------------------------------------------------------------
# 1. Medicaid, non-staggered TWFE event study (HonestDiD README), 5 pre and 2 post coefficients
# ---------------------------------------------------------------------------------------------------------------
url <- paste0("https://raw.githubusercontent.com/Mixtape-Sessions/Advanced-DID/",
              "45dbaa34141ee426d271fec1c8b4fccf06489244/Exercises/Data/ehec_data.dta")
tmp <- tempfile(fileext = ".dta")
download.file(url, tmp, mode = "wb", quiet = TRUE)
md5 <- unname(tools::md5sum(tmp))
cat("\nMedicaid data:", url, "\nMD5:", md5, "(expected 7612ade68e5a83bf3b1be6f40ca2c45f;",
    "SHA-256 449ba2e38df82c935c7ce78883c9a8768a90fb2e016990841fd96cd5e1523419, checked in the container)\n")
if (md5 != "7612ade68e5a83bf3b1be6f40ca2c45f") stop("the Medicaid data changed: MD5 differs")
df <- read_dta(tmp)
dfn <- df %>% filter(year < 2016 & (is.na(yexp2) | yexp2 != 2015)) %>%
  mutate(D = case_when(yexp2 == 2014 ~ 1, TRUE ~ 0))
twfe <- feols(dins ~ i(year, D, ref = 2013) | stfips + year, cluster = "stfips", data = dfn)
betahat <- unname(summary(twfe)$coefficients)
sigma <- unname(summary(twfe)$cov.scaled)
cat("\nbetahat:\n"); print(betahat)
cat("sigma:\n"); print(sigma)
med <- list(data_url = url, data_md5 = md5, n_obs = nobs(twfe), n_states = length(unique(dfn$stfips)),
            coef_names = names(coef(twfe)), betahat = betahat, sigma = sigma, n_pre = 5, n_post = 2)

orig <- constructOriginalCS(betahat = betahat, sigma = sigma, numPrePeriods = 5, numPostPeriods = 2)
cat("\nOriginal CI (first post):\n"); show(orig)
orig_avg <- constructOriginalCS(betahat = betahat, sigma = sigma, numPrePeriods = 5, numPostPeriods = 2,
                                l_vec = c(0.5, 0.5))
med$original <- tbl(orig); med$original_avg <- tbl(orig_avg)

mbar <- seq(0, 2, by = 0.25)
rm_clf <- createSensitivityResults_relativeMagnitudes(betahat = betahat, sigma = sigma, numPrePeriods = 5,
                                                     numPostPeriods = 2, Mbarvec = mbar)
cat("\nDeltaRM, C-LF (defaults: gridPoints 1000, seed 0):\n"); show(rm_clf)
rm_arp <- createSensitivityResults_relativeMagnitudes(betahat = betahat, sigma = sigma, numPrePeriods = 5,
                                                     numPostPeriods = 2, Mbarvec = mbar, method = "Conditional")
cat("\nDeltaRM, Conditional (ARP, no hybrid):\n"); show(rm_arp)
rm_clf_avg <- createSensitivityResults_relativeMagnitudes(betahat = betahat, sigma = sigma, numPrePeriods = 5,
                                                         numPostPeriods = 2, Mbarvec = mbar, l_vec = c(0.5, 0.5))
cat("\nDeltaRM, C-LF, average of the two post periods:\n"); show(rm_clf_avg)
med$rm_clf <- tbl(rm_clf); med$rm_arp <- tbl(rm_arp); med$rm_clf_avg <- tbl(rm_clf_avg)

mvec <- seq(0, 0.05, by = 0.005)
sd_flci <- createSensitivityResults(betahat = betahat, sigma = sigma, numPrePeriods = 5, numPostPeriods = 2,
                                    Mvec = mvec)
cat("\nDeltaSD, FLCI:\n"); show(sd_flci)
sd_flci_avg <- createSensitivityResults(betahat = betahat, sigma = sigma, numPrePeriods = 5, numPostPeriods = 2,
                                        Mvec = mvec, l_vec = c(0.5, 0.5))
cat("\nDeltaSD, FLCI, average:\n"); show(sd_flci_avg)
med$sd_flci <- tbl(sd_flci); med$sd_flci_avg <- tbl(sd_flci_avg)

# FLCI internals at a few M: the optimal affine combination and its half-length
med$flci_detail <- lapply(c(0, 0.01, 0.03), function(M) {
  f <- findOptimalFLCI(betahat = betahat, sigma = sigma, M = M, numPrePeriods = 5, numPostPeriods = 2)
  list(M = M, FLCI = unname(f$FLCI), optimalVec = unname(f$optimalVec), optimalHalfLength = f$optimalHalfLength,
       status = f$status)
})
cat("\nFLCI detail:\n"); print(med$flci_detail)

# Grid-level acceptance of the conditional (ARP) and C-LF tests, so the test compares point by point
med$rm_grid <- lapply(c(0.5, 1, 2), function(Mb) {
  a <- computeConditionalCS_DeltaRM(betahat = betahat, sigma = sigma, numPrePeriods = 5, numPostPeriods = 2,
                                    Mbar = Mb, hybrid_flag = "ARP")
  b <- computeConditionalCS_DeltaRM(betahat = betahat, sigma = sigma, numPrePeriods = 5, numPostPeriods = 2,
                                    Mbar = Mb, hybrid_flag = "LF")
  list(Mbar = Mb, grid_lb = min(a$grid), grid_ub = max(a$grid), n = nrow(a),
       accept_arp = as.integer(a$accept), accept_lf = as.integer(b$accept))
})

# Monte Carlo noise of C-LF: the same call with 20 seeds
med$rm_clf_seeds <- lapply(0:19, function(s) {
  r <- createSensitivityResults_relativeMagnitudes(betahat = betahat, sigma = sigma, numPrePeriods = 5,
                                                   numPostPeriods = 2, Mbarvec = c(0.5, 1, 1.5, 2), seed = s)
  list(seed = s, lb = r$lb, ub = r$ub)
})
cat("\nC-LF with 20 seeds (Mbar 0.5, 1, 1.5, 2): range of lb and ub\n")
L <- sapply(med$rm_clf_seeds, function(z) z$lb); U <- sapply(med$rm_clf_seeds, function(z) z$ub)
print(cbind(lb_min = apply(L, 1, min), lb_max = apply(L, 1, max), ub_min = apply(U, 1, min), ub_max = apply(U, 1, max)))

# Population identified sets (internal functions)
med$idset_rm <- lapply(mbar, function(Mb) c(Mbar = Mb, unlist(HonestDiD:::.compute_IDset_DeltaRM(
  Mbar = Mb, trueBeta = betahat, l_vec = c(1, 0), numPrePeriods = 5, numPostPeriods = 2))))
med$idset_sd <- lapply(mvec, function(M) c(M = M, unlist(HonestDiD:::.compute_IDset_DeltaSD(
  M = M, trueBeta = betahat, l_vec = c(1, 0), numPrePeriods = 5, numPostPeriods = 2))))
cat("\nIdentified sets:\n"); print(med$idset_rm); print(med$idset_sd)
out$medicaid <- med

# ---------------------------------------------------------------------------------------------------------------
# 2. Synthetic cases (numbers typed here, no data): other shapes of the problem
# ---------------------------------------------------------------------------------------------------------------
ar1 <- function(k, rho, s) { s^2 * rho^abs(outer(1:k, 1:k, "-")) }
cases <- list(
  B = list(betahat = c(0.30, -0.10, 0.20, 1.00, 1.30, 1.10), sigma = ar1(6, 0.5, 0.25), n_pre = 3, n_post = 3),
  C = list(betahat = c(-0.15, 0.80, 0.95), sigma = ar1(3, 0.3, 0.20), n_pre = 1, n_post = 2),
  D = list(betahat = c(0.02, 0.05, 0.10, 0.16, 0.40, 0.55), sigma = ar1(6, 0.0, 0.05), n_pre = 4, n_post = 2)
)
out$synthetic <- lapply(names(cases), function(nm) {
  cs <- cases[[nm]]
  cat("\n==== case", nm, "\n")
  r <- cs
  r$original <- tbl(constructOriginalCS(betahat = cs$betahat, sigma = cs$sigma, numPrePeriods = cs$n_pre,
                                        numPostPeriods = cs$n_post))
  r$rm_clf <- tbl(createSensitivityResults_relativeMagnitudes(betahat = cs$betahat, sigma = cs$sigma,
                  numPrePeriods = cs$n_pre, numPostPeriods = cs$n_post, Mbarvec = c(0, 0.5, 1, 2)))
  r$rm_arp <- tbl(createSensitivityResults_relativeMagnitudes(betahat = cs$betahat, sigma = cs$sigma,
                  numPrePeriods = cs$n_pre, numPostPeriods = cs$n_post, Mbarvec = c(0, 0.5, 1, 2),
                  method = "Conditional"))
  r$sd_flci <- tbl(createSensitivityResults(betahat = cs$betahat, sigma = cs$sigma, numPrePeriods = cs$n_pre,
                   numPostPeriods = cs$n_post, Mvec = c(0, 0.05, 0.1, 0.2)))
  lv <- rep(1 / cs$n_post, cs$n_post)
  r$sd_flci_avg <- tbl(createSensitivityResults(betahat = cs$betahat, sigma = cs$sigma, numPrePeriods = cs$n_pre,
                       numPostPeriods = cs$n_post, Mvec = c(0, 0.05, 0.1, 0.2), l_vec = lv))
  show(r$rm_clf); show(r$rm_arp); show(r$sd_flci); show(r$sd_flci_avg)
  r$name <- nm
  r
})

# ---------------------------------------------------------------------------------------------------------------
# 3. Universal base period of did::att_gt on the skill's synthetic panel (never-treated g = 0)
# ---------------------------------------------------------------------------------------------------------------
panel_file <- "tests/data/did_v250_panel.csv"
pan <- read.csv(panel_file)
cat("\npanel md5:", unname(tools::md5sum(panel_file)), "(expected 7498036256b9e987f01997bc34a57ea0)\n")
uni <- list()
for (cg in c("nevertreated", "notyettreated")) {
  a <- att_gt(yname = "y", tname = "t", idname = "id", gname = "g", data = pan, control_group = cg,
              base_period = "universal", bstrap = FALSE, cband = FALSE)
  v <- att_gt(yname = "y", tname = "t", idname = "id", gname = "g", data = pan, control_group = cg,
              base_period = "varying", bstrap = FALSE, cband = FALSE)
  es <- aggte(a, type = "dynamic", bstrap = FALSE, cband = FALSE)
  esv <- aggte(v, type = "dynamic", bstrap = FALSE, cband = FALSE)
  inf <- es$inf.function$dynamic.inf.func.e
  V <- t(inf) %*% inf / nrow(inf) / nrow(inf)
  uni[[cg]] <- list(gt = data.frame(g = a$group, t = a$t, att = a$att, se = a$se),
                    gt_varying = data.frame(g = v$group, t = v$t, att = v$att),
                    dynamic = data.frame(e = es$egt, att = es$att.egt, se = es$se.egt),
                    dynamic_varying = data.frame(e = esv$egt, att = esv$att.egt),
                    dynamic_vcov_if = unname(V))
  cat("\n", cg, "universal, dynamic:\n"); show(uni[[cg]]$dynamic)
}
out$universal_panel <- list(file = panel_file, md5 = unname(tools::md5sum(panel_file)), results = uni)

sink()
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null"),
           file.path(here, "output", "honestdid_v2100_reference.json"))
cat("written:", file.path(here, "output", "honestdid_v2100_reference.json"), "\n")
