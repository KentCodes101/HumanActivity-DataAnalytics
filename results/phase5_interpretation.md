# Phase 5 Interpretation

## Research question 1
Table 10 shows test accuracy of H0 80.49%, H1 93.42%, and H2 89.85%. H1 is highest on the test subjects, while validation-subject selection chose H2: LSTM at 96.62%; the comparison is interpreted with the per-subject spread from Step 4.

## Research question 2
For H2: LSTM, the three most frequent confusions are sitting -> standing (180), walking -> walking downstairs (31), and standing -> sitting (28). The largest pair is sitting/standing, which supports the Phase 3 hypothesis: Figure 4 shows that these static postures differ only by a small gravity-direction change. The paired raw-signal examples are in error_examples_phase5.png.

## Research question 3
Table 10 shows H0 app CV 96.61% versus 87.15% on validation subjects and H1 app CV 97.10% versus 94.27%. The Step 5 plot shows the same gap: random window CV mixes 50%-overlapping windows from the same subjects, whereas subject-held-out validation and test accuracy estimate performance on new people.

## Limitations
- All subjects were young adults, activities were scripted, and the phone was fixed at the waist.
- The test set has only 9 subjects, so metrics have substantial subject-level uncertainty.
- The 561 engineered features were designed by the dataset authors with knowledge of the activities.
- Each model was trained once on one subject split, so run-to-run variability was not estimated.
