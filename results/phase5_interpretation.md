# Phase 5 Interpretation

## Research question 1
Test accuracy: H0 80.49%, H1 93.42%, H2 89.85%. Validation-subject selection chose H2: LSTM (96.62% validation accuracy).

## Research question 2
The three most frequent off-diagonal confusions for H2: LSTM are listed in top_confusions_best_model.csv; these are the evidence used to assess the Phase 3 hypotheses.

## Research question 3
For H0, app CV is 96.61% versus 87.15% on validation subjects; for H1, app CV is 97.10% versus 94.27%. The gap is consistent with random window CV mixing overlapping windows from the same subjects.

## Limitations
- All subjects were young adults, activities were scripted, and the phone was fixed at the waist.
- The test set has only 9 subjects, so metrics have substantial subject-level uncertainty.
- The 561 engineered features were designed by the dataset authors with knowledge of the activities.
- Each model was trained once on one subject split, so run-to-run variability was not estimated.
