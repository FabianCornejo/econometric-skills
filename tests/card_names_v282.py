"""Expected study card suggestions for the names added in v2.8.2 (review r4 of v2.8.1, S3-3), and names that must
stay without a suggestion. tests/test_v281.py requires every CARD_SYNONYMS entry to have a case in its own table or in
this one; tests/test_v282.py checks this table. Not part of the package."""

EXPECT_V282 = {
    "identifying_assumptions": "assumption", "identification_assumptions": "assumption",
    "key_assumptions": "assumption",
    "dep_var": "y", "depvar": "y", "dependent_var": "y", "dependent_variables": "y", "outcome_vars": "y",
    "outcome_variables": "y", "y_var": "y",
    "treatment_vars": "treatment", "treatment_variables": "treatment",
    "control_vars": "W", "confounding_variables": "W",
    "excluded_instruments": "Z", "instrument_var": "Z", "instrument_vars": "Z", "instrument_variables": "Z",
    "research_questions": "question",
    # no suggestion: another meaning in some design (iv is also the estimator; x_vars and covariate_vars are X in a
    # heterogeneity study and W elsewhere; control_group is a group, not variables), or only a look-alike spelling
    "iv": None, "ivs": None, "x_vars": None, "covariate_vars": None, "control_group": None, "controls_used": None,
    "dep": None, "deps": None, "vars": None, "variables": None, "instrumented": None, "endogenous": None,
    "treatment_group": None, "outcome_window": None, "questions_asked": None,
}
