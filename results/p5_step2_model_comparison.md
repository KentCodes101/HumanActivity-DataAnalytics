# Phase 5 Step 2: Judging model differences

The best model by validation-subject accuracy is H2: LSTM. Its per-subject accuracy range is 35.37 percentage points. A smaller overall difference is not treated as decisive unless one model wins on every subject.

H0 vs H1: test accuracies 80.49% vs 93.42% (difference 12.93 points); subject wins H0=0, H1=9, ties=0. H1 has a consistent advantage on all nine subjects despite a smaller difference.

H0 vs H2: test accuracies 80.49% vs 89.85% (difference 9.37 points); subject wins H0=1, H2=8, ties=0. Do not claim a winner: the difference is smaller than the range and is not consistent across subjects.

H1 vs H2: test accuracies 93.42% vs 89.85% (difference 3.56 points); subject wins H1=6, H2=3, ties=0. Do not claim a winner: the difference is smaller than the range and is not consistent across subjects.
