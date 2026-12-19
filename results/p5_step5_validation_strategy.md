# Phase 5 Step 5: Validation-strategy comparison

H0: app cross-validation 96.61%, validation-subject accuracy 87.15%, test accuracy 80.49%.
H1: app cross-validation 97.10%, validation-subject accuracy 94.27%, test accuracy 93.42%.

The app-to-validation gap is 9.46 percentage points for H0 and 2.83 points for H1. The random-window score overstates the subject-held-out score more for H0 (9.46 points) than for H1 (2.83 points).
The validation-to-test gap is 6.66 percentage points for H0 and 0.86 points for H1.

A likely reason for the app-to-validation gap is that the app cross-validation splits windows at random. Consecutive windows overlap by 50%, so folds can contain nearly identical windows from the same person, which makes the score optimistic for new people. This step does not test that reason. The subject-held-out validation and test scores measure generalization to unseen subjects and are the appropriate estimates for that purpose.

The subject-held-out scores are better than app cross-validation, but they are not exact. The validation score comes from only 4 subjects, and the selected model is the one with the highest validation score among the candidates, which makes that score slightly optimistic. The validation-to-test gap mixes model error with differences between the two groups of people, so it should not be over-interpreted. The test set has only 9 subjects.
The ranking by validation-subject accuracy (H2 > H1 > H0) differs from the ranking by test accuracy (H1 > H2 > H0). With only 4 validation subjects, the validation score is a noisy guide.

H2 is omitted from the comparison because it was trained with trainnet rather than the Classification Learner app, so an app cross-validation accuracy is not applicable.

## Disclosures

- H0 app cross-validation (96.61%) was computed by a 5-fold cvpartition loop in p4a_H0.m, not read from the Classification Learner app. It uses the same random-window 5-fold design as the app.
- H1 app cross-validation (97.10%) was transcribed from the Classification Learner model list into p4b_H1.m. Re-verify it against the app before submission.
- Each model was trained once on one split, so there is no estimate of run-to-run variability.
