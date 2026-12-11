# Project Lead and Data Analyst Results

This document explains the results produced by Role 1, the Project Lead and Integrator, Role 3, the Data Analyst, and Role 4, the Classical ML Modeler, across the project phases. The role assignments follow the project handout. The Project Lead integrates the work of all roles; the Data Analyst owns Phase 3, Model H0, and the H0 contribution to Phase 5; the Classical ML Modeler owns Model H1 and the H1 contribution to Phase 5.

## 1. How the roles fit into the project

The project uses the same subject-wise split for every model:

- 17 subjects for training: `results/split.mat` and `results/phase2_data.mat`
- 4 subjects for validation and model selection
- 9 subjects for the final test set

The Data Engineer creates the trusted data record and subject-wise split. The Data Analyst turns the cleaned raw windows into interpretable exploratory results and the simple-statistics baseline H0. The Classical ML Modeler builds H1, while the Deep Learning Modeler builds H2. The Project Lead collects all handoffs, checks that the comparison uses the same split and metrics, and turns the findings into the final Phase 5 conclusions.

## 2. Data Analyst results

### Phase 3: Explore

The Data Analyst used only the training subjects for the exploratory figures and built the H0 feature tables for training, validation, and test. Each H0 window contains 18 predictors: the mean and standard deviation of each of the nine raw sensor channels.

The saved tables are in [`h0_tables.mat`](../results/h0_tables.mat), with 5,990 training rows, 1,362 validation rows, and 2,947 test rows. The four required figures are:

- [`fig1_class_balance.png`](../results/fig1_class_balance.png): training-window counts by activity. The classes are mildly imbalanced; laying is largest at 1,128 windows and walking downstairs is smallest at 804.
- [`fig2_body_acc_windows.png`](../results/fig2_body_acc_windows.png): representative body-acceleration windows for the six activities. Dynamic activities show stronger periodic movement than static postures.
- [`fig3_std_total_acc_x.png`](../results/fig3_std_total_acc_x.png): motion amount by activity. Walking downstairs has the largest median standard deviation, about 0.365 g, while sitting and standing are both about 0.003 g.
- [`fig4_gravity_direction.png`](../results/fig4_gravity_direction.png): mean gravity direction. Laying is clearly separated because gravity shifts toward the y- and z-axes; sitting and standing remain close and are the hardest static pair to separate.

These results produced two hypotheses for Phase 5: sitting and standing would be frequently confused, and walking upstairs would be more similar to walking than to walking downstairs when only motion amount is considered. The numerical summaries are in [`p3_fig1_counts.csv`](../results/p3_fig1_counts.csv), [`p3_fig3_std_summary.csv`](../results/p3_fig3_std_summary.csv), and [`p3_fig4_gravity_means.csv`](../results/p3_fig4_gravity_means.csv).

### Phase 4: Model H0

The Data Analyst trained and compared four simple-statistics classifiers using five-fold random-window cross-validation for the app-style score, while selecting the final candidate using the four held-out validation subjects. The selected model was the bagged-tree ensemble (`mEnsemble`):

- App cross-validation accuracy: 96.61%
- Validation-subject accuracy: 87.15%
- Final test accuracy: 80.49%

The model, selected settings, and finalized predictions are stored in [`modelH0.mat`](../results/modelH0.mat), [`settings_log_H0.csv`](../results/settings_log_H0.csv), and [`yfitH0.mat`](../results/yfitH0.mat). The reusable prediction function is [`predictH0.m`](../scripts/predictH0.m).

The main H0 weakness is separating dynamic activities from one another, especially walking and walking upstairs. Its strongest class is laying, while walking has the lowest recall and F1. The full per-class counts and scores are in [`per_class_metrics_H0.csv`](../results/per_class_metrics_H0.csv).

### Phase 5: H0 contribution

The H0 Phase 5 handoff converts the saved predictions into the H0 row of Table 10 and the class-level precision, recall, F1, TP, FP, and FN values. The current integrated Step 1 script is [`p5_step1_metrics.m`](../scripts/p5_step1_metrics.m), and its H0 outputs are [`metrics_H0.csv`](../results/metrics_H0.csv), [`per_class_metrics_H0.csv`](../results/per_class_metrics_H0.csv), and [`p5_step1_H0.mat`](../results/p5_step1_H0.mat).

H0's aggregate results are 80.02% macro recall and 80.00% macro F1. The most frequent individual H0 confusion is walking predicted as walking upstairs, with 115 test windows.

## 3. Data Engineer results

### Phases 1-2: Obtain and scrub

Role 2 established the data foundation used by every later model. Phase 1 obtained the official UCI Human Activity Recognition Using Smartphones dataset, recorded the source and dataset details in [`dataset_record.csv`](../results/dataset_record.csv), and saved the imported data in [`phase1_data.mat`](../data/phase1_data.mat). The obtain script verified the six activity labels, 561 feature names, both provider train/test folders, and all nine raw inertial-signal channels per window. It also checked that representative raw-signal calculations matched the corresponding feature columns, preventing row or channel misalignment.

Phase 2 scrubbed and organized the data for modeling. The checks found no missing values in features, raw signals, labels, or subject IDs; matching row counts across the feature, label, subject, and raw-signal files; and matching labels against `activity_labels.txt`. It preserved the official 2,947-window test set from 9 subjects and created a seeded subject split of 17 training subjects and 4 validation subjects from the 21 provider training subjects. The split is saved in [`split.mat`](../results/split.mat), and the aligned 128-by-9 sequence cells, labels, and subject IDs are in [`phase2_data.mat`](../results/phase2_data.mat).

The Phase 2 outputs also include [`window_counts.csv`](../results/window_counts.csv) and the scrub decision report [`scrub_decisions.txt`](../results/scrub_decisions.txt). The raw-to-feature alignment checks reached a minimum correlation of 1.00 for the compared columns in the training, validation, and test sets. These products allowed H0, H1, and H2 to use identical windows, labels, class order, and subject partitions.

### Phase 5 Steps 3-4: Confusions and per-subject analysis

Role 2 used the saved predictions from all three models and did not retrain or re-evaluate a model. The canonical script is [`p5_step3_confusion.m`](../scripts/p5_step3_confusion.m). It produced one confusion chart and CSV for each model, selected H2 using validation-subject accuracy, and compared the observed errors with the Phase 3 hypotheses. The selected H2 model's top errors were sitting predicted as standing (180 windows), walking predicted as walking downstairs (31), and standing predicted as sitting (28). The sitting/standing hypothesis was supported; the hypothesis that upstairs would be confused with walking more than downstairs was not supported by the final counts.

The per-subject handoff is produced by [`p5_step4_per_subject.m`](../scripts/p5_step4_per_subject.m). For the selected H2 model, accuracy ranged from 64.63% for subject 10 to 100.00% for subject 24. The complete nine-subject table is [`p5_step4_per_subject.csv`](../results/p5_step4_per_subject.csv), with the all-model comparison in [`p5_step4_per_subject_all_models.csv`](../results/p5_step4_per_subject_all_models.csv). These outputs supplied the Project Lead with the subject spread used to judge whether model differences were meaningful.

## 4. Classical ML Modeler results

### Phase 4: Model H1 with engineered features

Role 4 built the H1 feature tables from the 561 engineered features supplied with the UCI HAR data. The workflow preserved the project split: 5,990 training windows from 17 subjects, 1,362 validation windows from 4 subjects, and 2,947 test windows from 9 subjects. Each table contains 561 predictors plus the `Activity` response. The reproducible table-building and model workflow is [`p4b_H1.m`](../scripts/p4b_H1.m), and the saved tables are in [`h1_tables.mat`](../results/h1_tables.mat).

The Classical ML Modeler compared models in Classification Learner and selected the model with the best subject-held-out validation accuracy:

| Candidate | App CV | Validation subjects |
|---|---:|---:|
| Bagged Trees | 94.20% | 85.98% |
| Narrow Neural Network | 96.30% | 91.19% |
| Efficient Linear SVM | 97.10% | 94.27% |

The winner was the Efficient Linear SVM. Its generated function applies PCA retaining 95% of variance, which resulted in 66 components, then fits a one-versus-one multiclass linear SVM. The exported, reusable implementation is [`trainClassifierH1.m`](../scripts/trainClassifierH1.m). The candidate settings and validation results are recorded in [`settings_log_H1.csv`](../results/settings_log_H1.csv).

### Phase 4: Final H1 prediction and model handoff

After the winner was fixed, Role 4 evaluated the finalized model once on the 9-subject test set and saved the predictions in [`yfitH1.mat`](../results/yfitH1.mat). The H1 workflow also produced [`metrics_row_H1.csv`](../results/metrics_row_H1.csv), [`perclass_H1.csv`](../results/perclass_H1.csv), and [`confusion_H1.png`](../results/confusion_H1.png). These files provide the direct modeler handoff to the Project Lead and the later Phase 5 scripts.

### Phase 5 Step 1: H1 metrics

The integrated Phase 5 Step 1 results for H1 are in [`metrics_H1.csv`](../results/metrics_H1.csv), [`per_class_metrics_H1.csv`](../results/per_class_metrics_H1.csv), [`confusion_phase5_H1.csv`](../results/confusion_phase5_H1.csv), and [`p5_step1_H1.mat`](../results/p5_step1_H1.mat):

- App cross-validation accuracy: 97.10%
- Validation-subject accuracy: 94.27%
- Final test accuracy: 93.42%
- Macro recall: 93.32%
- Macro F1: 93.31%

H1 improved substantially over H0 because the engineered time-domain and frequency-domain features retain information that is lost when H0 is reduced to only channel means and standard deviations. The strongest H1 class is laying, with 100% recall and F1. The remaining classes are also balanced, with recalls from 88.80% for sitting to 95.36% for walking. The largest individual H1 confusion is sitting predicted as standing, with 53 windows, followed by standing predicted as sitting, with 45 windows. This shows that the engineered features greatly improve the overall classifier while the static-posture distinction remains difficult.

### Role 4 contribution to the integrated Phase 5 conclusion

H1 achieved the highest final test accuracy of the three models at 93.42%. It beat H0 for all nine test subjects, so the Project Lead reports that advantage as consistent. H1 was not selected as the final model under the project protocol because H2 had the highest validation-subject accuracy, 96.62%; the H1-versus-H2 test difference was therefore reported cautiously rather than treated as decisive. Role 4's H1 tables, generated function, settings log, saved predictions, and metrics are the evidence supporting that comparison.

## 5. Deep Learning Modeler results

### Phase 4: Model H2 with an LSTM

Role 5 trained H2 directly on the Phase 2 raw sequences: 128 time steps by 9 sensor channels per window. The network uses a z-score-normalized sequence input, one 100-unit LSTM layer with last-output mode, 20% dropout, a six-class fully connected output, and softmax. Training uses Adam with learning rate 0.001, mini-batches of 64, 30 epochs, and validation every 50 iterations. The workflow and safeguards are in [`p4c_H2.m`](../scripts/p4c_H2.m).

The network was tuned using the four validation subjects, and the official test set was evaluated only after the settings were fixed. The saved handoff consists of [`netH2.mat`](../results/netH2.mat), [`yfitH2.mat`](../results/yfitH2.mat), [`settings_log_H2.csv`](../results/settings_log_H2.csv), [`metrics_H2.csv`](../results/metrics_H2.csv), [`H2_training_progress.png`](../results/H2_training_progress.png), and [`H2_confusion.png`](../results/H2_confusion.png). H2 has no app-style cross-validation score because it was trained with `trainnet`, so its App CV value is correctly recorded as not applicable.

The training-progress figure comes from the rerun-only script [`p4c_H2_progress.m`](../scripts/p4c_H2_progress.m), which repeats the final settings for visualization and does not replace the saved network or evaluate the test set. The rerun reached 96.62% validation accuracy, exactly matching the original run, so there was no reported difference.

### H2 results and interpretation

H2 achieved 96.62% validation-subject accuracy and 89.85% final test accuracy. Its macro recall was 89.93% and its macro F1 was 89.70%. The model was strong on the walking classes, with recall from 91.94% to 98.81%, but sitting recall fell to 61.71%. The largest H2 error was sitting predicted as standing, which is consistent with the similar static-posture signal patterns identified in Phase 3. The full class-level results are in [`per_class_metrics_H2.csv`](../results/per_class_metrics_H2.csv).

H2 was selected as the best model under the project protocol because it had the highest validation-subject accuracy. Its lower final test accuracy than H1 demonstrates why the Project Lead reports validation-based model selection and final test performance as separate results.

### Phase 5 Step 5: Validation-strategy comparison

Role 5 also produced the validation-strategy comparison using [`p5_step5_validation_strategy.m`](../scripts/p5_step5_validation_strategy.m). For H0, app cross-validation was 96.61%, validation-subject accuracy was 87.15%, and test accuracy was 80.49%. For H1, the corresponding values were 97.10%, 94.27%, and 93.42%. The app-to-validation gaps were 9.46 points for H0 and 2.83 points for H1; the validation-to-test gaps were 6.66 and 0.86 points. The comparison concludes that random-window app CV is optimistic because overlapping windows from the same subject can appear in different folds. The generated explanation and figures are [`p5_step5_validation_strategy.md`](../results/p5_step5_validation_strategy.md), [`p5_step5_validation_strategy.csv`](../results/p5_step5_validation_strategy.csv), and [`p5_step5_validation_strategy.png`](../results/p5_step5_validation_strategy.png).

## 6. Project Lead results

### Phases 1-4: Integration and handoffs

The Project Lead does not replace the Data Engineer's obtain/scrub work or the model owners' training work. Instead, the Project Lead integrates their outputs into one reproducible project. The key integration checks are:

- all models use the same subject split and the same activity order;
- the three saved prediction vectors `yfitH0`, `yfitH1`, and `yfitH2` have the same test-window length;
- model selection is based on validation-subject accuracy, not test accuracy;
- the test set is evaluated only after model settings are fixed.

The integrated Phase 4 inputs are the saved tables, models, settings logs, and prediction files in `results/`.

### Phase 5 Step 1: Combined metrics table

The Project Lead's integrated metrics table is [`metrics_phase5.csv`](../results/metrics_phase5.csv). It combines the three model handoffs:

| Model | App CV | Validation subjects | Test accuracy | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| H0: simple statistics | 96.61% | 87.15% | 80.49% | 80.02% | 80.00% |
| H1: engineered features | 97.10% | 94.27% | 93.42% | 93.32% | 93.31% |
| H2: LSTM | not applicable | 96.62% | 89.85% | 89.93% | 89.70% |

The table shows that H1 has the highest test accuracy, but H2 has the highest validation-subject accuracy and is therefore the selected best model under the stated protocol. Those are different conclusions because the project separates model selection from final test evaluation.

### Phase 5 Step 2: Judging differences

The Project Lead applies the per-subject spread rule rather than treating every percentage-point difference as meaningful. The written result is in [`p5_step2_model_comparison.md`](../results/p5_step2_model_comparison.md):

- H1 beats H0 on all nine test subjects, so the H1 advantage is consistent.
- H2 beats H0 on eight of nine subjects, but the difference is smaller than the per-subject range and is not consistent enough to declare a winner under the rule.
- H1 beats H2 on six subjects and H2 beats H1 on three, so the test-accuracy difference is not treated as decisive.

The best model's per-subject accuracy ranges from 64.63% to 100.00%, a 35.37-point spread. This is why the Project Lead reports the comparison cautiously.

### Phase 5 Steps 3-4: Confusions and subject variation

The Project Lead integrates the confusion and per-subject handoffs into the final discussion. H2 is selected by validation-subject accuracy and has these three largest test confusions:

1. sitting predicted as standing: 180 windows;
2. walking predicted as walking downstairs: 31 windows;
3. standing predicted as sitting: 28 windows.

The sitting/standing pair supports the Data Analyst's Phase 3 hypothesis because those postures have similar motion levels and only a small gravity-direction difference. The confusion charts and hypothesis evidence are in [`p5_step3_confusion_H2.png`](../results/p5_step3_confusion_H2.png), [`p5_step3_top_confusions.csv`](../results/p5_step3_top_confusions.csv), and [`p5_step3_hypotheses.csv`](../results/p5_step3_hypotheses.csv).

The per-subject chart is [`p5_step4_per_subject.png`](../results/p5_step4_per_subject.png). H2 ranges from 64.63% for subject 10 to 100.00% for subject 24, showing why a nine-subject test set requires cautious interpretation.

### Phase 5 Steps 5-7: Validation strategy, research questions, and limitations

The validation-strategy comparison is in [`p5_step5_validation_strategy.png`](../results/p5_step5_validation_strategy.png) and [`p5_step5_validation_strategy.md`](../results/p5_step5_validation_strategy.md). It explains why random-window app cross-validation is optimistic: neighboring windows overlap by 50%, so windows from the same person can appear in both random folds. Subject-held-out validation and test accuracy better estimate performance on new people.

The final research-question answers and limitations are in [`phase5_interpretation.md`](../results/phase5_interpretation.md). The Project Lead's interpretation is:

- engineered features (H1) produce the highest final test accuracy, while the LSTM (H2) is selected by validation-subject accuracy;
- the hardest confusion is sitting versus standing, consistent with the Data Analyst's gravity-direction findings;
- app cross-validation is higher than subject-held-out performance because of overlapping windows and subject leakage across random folds;
- the results are limited by the nine-subject test set, scripted activities, young adult participants, waist-mounted phone placement, author-designed engineered features, and one fixed subject split.

## 7. Overall contribution

The Data Engineer provides the trusted data and subject split; the Data Analyst explains what the signals look like and how far simple statistics can go; the Classical ML Modeler supplies the engineered-feature baseline; and the Deep Learning Modeler supplies the sequence model and validation-strategy analysis. The Project Lead uses these handoffs to produce a consistent comparison and defensible conclusions. Together, the roles connect the data checks and exploratory hypotheses to the model-selection, confusion, validation, and limitation statements in Phase 5.
