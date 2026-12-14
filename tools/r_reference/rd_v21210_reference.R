# Reference for v2.12.10 (causal.select_bandwidth with rdrobust installed):
#  - rdrobust::rdbwselect(y, x, c = cutoff, bwselect = "mserd"), the MSE-optimal bandwidth h of Calonico,
#    Cattaneo and Titiunik, on two sharp designs (one with missing outcomes dropped first).
# rdrobust (GPL-2) is not shipped: only numbers go to the output.
# Data: tests/data/rd_v21210.csv, built by tools/r_reference/make_rd_v21210_data.py.
#
# Run from the repository root:
#     Rscript tools/r_reference/rd_v21210_reference.R
# Packages (installed from CRAN into R_LIBS_USER if missing): rdrobust, jsonlite.
# Output: tools/r_reference/output/rd_v21210_reference.txt (everything printed) and .json (the numbers).

pkgs <- c("rdrobust", "jsonlite")
user_lib <- Sys.getenv("R_LIBS_USER")
dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(user_lib, .libPaths()))
for (p in pkgs) if (!requireNamespace(p, quietly = TRUE))
  install.packages(p, lib = user_lib, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages({
  library(rdrobust)
  library(jsonlite)
})

here <- "tools/r_reference"
dir.create(file.path(here, "output"), showWarnings = FALSE)
txt <- file.path(here, "output", "rd_v21210_reference.txt")
sink(txt, split = TRUE)
cat("R:", R.version.string, "\n")
for (p in pkgs) cat(p, ":", as.character(packageVersion(p)), "\n")
cat("data MD5:", unname(tools::md5sum("tests/data/rd_v21210.csv")), "\n")

dat <- read.csv("tests/data/rd_v21210.csv")
out <- list()
for (s in c("R1", "R2")) {
  d <- dat[dat$set == s, ]
  d <- d[is.finite(d$x) & is.finite(d$y), ]
  cut <- if (s == "R1") 0 else 0.5
  bw <- rdbwselect(d$y, d$x, c = cut, bwselect = "mserd")
  h <- as.numeric(bw$bws[1, 1])
  out[[s]] <- list(n = nrow(d), cutoff = cut, h = h)
  cat(sprintf("\n%s n %d  cutoff %.3g  h (mserd) %.15g\n", s, nrow(d), cut, h))
}
sink()
write_json(out, file.path(here, "output", "rd_v21210_reference.json"), digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
