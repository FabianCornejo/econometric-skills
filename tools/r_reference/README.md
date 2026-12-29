# Reference numbers from R

Some functions are replicated against R packages that the CI and the development container do not have. Each script
here runs **once**, on a machine with R; the numbers it writes are then fixed in the tests, with the script as their
documented origin. The scripts are not part of the skill package.

| Script | Replicates | Panel | Used by |
|---|---|---|---|
| `did_v250_reference.R` | `causal.did_imputation` against R `didimputation`; `causal.twfe_weights` against R `TwoWayFEWeights` | `tests/data/did_v250_panel.csv` (built by `make_did_v250_panel.py`, seed fixed, MD5 `7498036256b9e987f01997bc34a57ea0`) | `tests/test_v250.py` |
| `ovb_bounds_v26_reference.R` | `specification.ovb_bounds` against R `sensemakr` (Cinelli-Hazlett bounds "k times as strong") | Darfur (shipped with `sensemakr`, GPL-3: only summary statistics and bounds are written out, not the data) and `tests/data/ovb_v26.csv` (built by `make_ovb_v26_data.py`, seed fixed, MD5 `6f2c9fedb4c7013f2bda41593c8dc118`) | `tests/test_v26.py` |
| `cox_v267_reference.R` | `survival.cox` robust and clustered SEs against R `survival::coxph(robust = TRUE)`, with tied event times (Efron, Breslow), strata and clusters | `tests/data/cox_v267_ties.csv` (built by `make_cox_v267_data.py`, seed fixed, MD5 `2f3208abc49008226448c7dab928fc30`); run on R 4.6.2 with survival 3.8.12 | `tests/test_show_text.py`, `tools/validation_diffs.py` |
| `detectable_v21238_reference.R` | `inference.detectable_effect` against base R `power.t.test(strict = TRUE)`: the effect, in standard errors, that a two-sided one-sample t test detects with a given power, on a grid of 8 degrees of freedom, 4 levels and 4 powers | none (no data file); run on R 4.6.2. R documents its noncentral t up to a noncentrality of 37.62 and gives no warning beyond it: the test uses the 116 cells of the 128 within that limit | `tests/test_inference.py`, `tools/validation_diffs.py` |

Run from the repository root:

```
Rscript tools/r_reference/did_v250_reference.R
```

It installs the missing CRAN packages, prints everything to `output/did_v250_reference.txt` and saves the numbers to
`output/did_v250_reference.json`. Commit both files: they are the record of where the test numbers came from (R and
package versions included).

If the script reports a different MD5 for the panel, the CSV changed on the way (usually CRLF line endings on Windows;
`.gitattributes` keeps `tests/data/*.csv` with LF). Do not fix numbers from a run on a different panel.
