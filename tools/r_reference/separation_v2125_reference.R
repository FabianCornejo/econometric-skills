# Reference for causal.propensity_score (v2.12.5): separation verdicts from R's detectseparation (Kosmidis,
# Schumacher and Schwendinger; the linear program of Konis 2007) and logit fits from glm(family = binomial).
#
# Runs once, on a machine with R; tests/test_v2125.py reads the .json it writes (committed in output/, with the
# .txt that records the R and detectseparation versions). detectseparation is GPL-3 and this repository is MIT:
# only its verdicts (separated or not) go to the output, no code or text of the package.
# Data: tests/data/separation_v2125.csv, built by tools/r_reference/make_separation_v2125_data.py (sets A to H).
#
# Run from the repository root:
#     Rscript tools/r_reference/separation_v2125_reference.R
# Packages (installed from CRAN into R_LIBS_USER if missing): detectseparation, jsonlite.
# Output: tools/r_reference/output/separation_v2125_reference.txt (everything printed) and .json (the numbers).

pkgs <- c("detectseparation", "jsonlite")
user_lib <- Sys.getenv("R_LIBS_USER")
dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(user_lib, .libPaths()))
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE))
  install.packages(p, lib = user_lib, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages({
  library(detectseparation)
  library(jsonlite)
})

here <- "tools/r_reference"
dir.create(file.path(here, "output"), showWarnings = FALSE)
txt <- file.path(here, "output", "separation_v2125_reference.txt")
sink(txt, split = TRUE)
cat("R:", R.version.string, "\n")
cat("detectseparation:", as.character(packageVersion("detectseparation")), "\n")
cat("jsonlite:", as.character(packageVersion("jsonlite")), "\n")

dat <- read.csv("tests/data/separation_v2125.csv")
formulas <- list(A = d ~ x1, B = d ~ x1 + z, C = d ~ x1 + x2, D = d ~ x1, E = d ~ x1 + x2 + x3,
                 F = d ~ b1 + b2 + b3, H = d ~ b1 + b2 + b3, G = d ~ x1 + z)
out <- list()
for (s in names(formulas)) {
  sub <- dat[dat$set == s, ]
  ds <- glm(formulas[[s]], family = binomial("logit"), data = sub, method = "detect_separation")
  cat("\nset", s, "n", nrow(sub), "separation:", ds$outcome, "\n")
  print(ds$coefficients)
  rec <- list(n = nrow(sub), separation = isTRUE(ds$outcome),
              infinite = names(ds$coefficients)[is.infinite(ds$coefficients)])
  if (!isTRUE(ds$outcome)) {
    fit <- glm(formulas[[s]], family = binomial("logit"), data = sub,
               control = glm.control(epsilon = 1e-14, maxit = 200))
    cat("glm converged:", fit$converged, "\n")
    print(coef(fit), digits = 15)
    rec$converged <- fit$converged
    rec$coef <- as.list(coef(fit))
    rec$fitted <- unname(fitted(fit))
  }
  out[[s]] <- rec
}
sink()
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "output", "separation_v2125_reference.json"))
cat("wrote", file.path(here, "output", "separation_v2125_reference.json"), "\n")
