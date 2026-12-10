# Phase 5 Step 5: Validation-strategy comparison

H0 app cross-validation is 96.61%, validation-subject accuracy is 87.15%, and test accuracy is 80.49%.
H1 app cross-validation is 97.10%, validation-subject accuracy is 94.27%, and test accuracy is 93.42%.

The app-to-validation gap is 9.46 percentage points for H0 and 2.83 points for H1.
The validation-to-test gap is 6.66 percentage points for H0 and 0.86 points for H1.

The app cross-validation score is optimistic for performance on new people because it randomly splits windows while overlapping windows from the same subject remain in both folds. Consecutive windows overlap by 50%, so the folds can contain highly similar windows from the same person. The subject-held-out validation and test scores are the appropriate estimates for generalization to unseen subjects.

H2 is omitted from this comparison because it was trained with trainnet rather than the Classification Learner app, so an app cross-validation accuracy is not applicable.
