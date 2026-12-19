%% Human Activity Recognition Final Project
% CPE311 Human Activity Recognition
% Report format: MATLAB Live Script report prepared from the saved project outputs. All model comparisons use the common subject-wise split and the final test set is kept separate from model selection.

%% Obtain
% The project uses the official UCI Human Activity Recognition Using Smartphones dataset. The source is https://archive.ics.uci.edu/dataset/240, downloaded on 02-Dec-2026 under the Creative Commons Attribution 4.0 International license. The group used MATLAB R2026a (desktop) and R2026b (MATLAB Online), since some members could not install the desktop version; both satisfy the R2024a-or-later requirement. Files used are the provider feature, label, and subject files; the nine inertial-signal channels per set; activity_labels.txt; and features.txt. The modeling data preserve both the 561 engineered features and the original 128-sample raw sequences.
% The table below keeps the short source facts readable. The license and file list are documented in the paragraph above rather than being forced into a wide table column.
% Locate the project root portably: walk up from the current folder until a folder with results/ and scripts/ is found
% (works from the project root, report/, or scripts/, on MATLAB Desktop and MATLAB Online).
projectRoot = pwd;
while ~(isfolder(fullfile(projectRoot, "results")) && isfolder(fullfile(projectRoot, "scripts"))) ...
        && ~strcmp(projectRoot, fileparts(projectRoot))
    projectRoot = fileparts(projectRoot);
end
assert(isfolder(fullfile(projectRoot, "results")), "Run this from inside the CPE311_Project folder.");
resultsDir = fullfile(projectRoot, "results");
scriptsDir = fullfile(projectRoot, "scripts");

datasetCell = readcell(fullfile(resultsDir, "dataset_record.csv"), "Delimiter", ",");
datasetItems = strings(size(datasetCell, 1) - 1, 1);
datasetValues = strings(size(datasetCell, 1) - 1, 1);
for k = 2:size(datasetCell, 1)
    datasetItems(k - 1) = string(datasetCell{k, 1});
    datasetValues(k - 1) = string(datasetCell{k, 2});
end
shortDatasetItems = ["Download date"; "Train windows"; "Test windows"; "Train subjects"; "Test subjects"; "MATLAB release"];
shortDatasetValues = [datasetValues(2); datasetValues(5); datasetValues(7); datasetValues(6); datasetValues(8); datasetValues(10)];
datasetSummary = table(shortDatasetItems, shortDatasetValues, ...
    'VariableNames', {'Item', 'Value'});
disp(datasetSummary)

%% Scrub
% Phase 2 performed the data checks and created a subject-wise split. No missing values were found in the feature matrices, raw-signal windows, labels, or subject identifiers. Row counts, labels, and raw-signal alignment were consistent across the corresponding files. Each raw window is arranged as 128 time steps x 9 sensor channels.
% The split contains 17 training subjects, 4 validation subjects, and 9 untouched provider test subjects. The window counts below are the counts used by every model. The split and cleaned arrays are saved in results/split.mat and results/phase2_data.mat. Validation subjects are held out from training and test subjects are not used for model selection. The 21 provider training subjects were divided at random with rng(311) and randperm: training subjects 1, 3, 6, 7, 8, 11, 14, 16, 17, 21, 22, 25, 26, 27, 28, 29, 30; validation subjects 5, 15, 19, 23. The provider test subjects are 2, 4, 9, 10, 12, 13, 18, 20, 24. No subject appears in more than one set. The split is by subject rather than by window because consecutive windows overlap by 50%, so a random window split would place nearly identical windows in training and validation. Raw-signal and feature alignment was confirmed by recomputing nine features from the raw sequences; the lowest correlation was 1.00000 in the training, validation, and test sets. All Scrub decisions are recorded in results/scrub_decisions.txt.
windowCounts = readtable(fullfile(resultsDir, "window_counts.csv"), "TextType", "string", "VariableNamingRule", "preserve");
windowSummary = table(windowCounts.Activity, windowCounts.Train, windowCounts.Validation, windowCounts.Test, windowCounts.Total, ...
    'VariableNames', {'Activity', 'Train', 'Validation', 'Test', 'Total'});
disp(windowSummary)

%% Explore
% Phase 3 uses training subjects for descriptive analysis and produces the four figures below. Each figure is placed in its own report section so its image and interpretation remain readable at normal PDF zoom.

%% Figure 1 - Class balance
I = imread(fullfile(resultsDir, "fig1_class_balance.png"));
figure("Name", "Figure 1 - Class balance", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Figure 1 interpretation
% Figure 1. Class balance. The training set contains 5,990 windows. Laying is the largest class (1,128 windows) and walking downstairs is the smallest (804 windows), so the imbalance is mild rather than extreme.

%% Figure 2 - Body acceleration
I = imread(fullfile(resultsDir, "fig2_body_acc_windows.png"));
figure("Name", "Figure 2 - Body acceleration", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Figure 2 interpretation
% Figure 2. Representative body-acceleration windows. Dynamic activities show stronger periodic motion, while sitting, standing, and laying are comparatively static.

%% Figure 3 - Motion amount
I = imread(fullfile(resultsDir, "fig3_std_total_acc_x.png"));
figure("Name", "Figure 3 - Motion amount", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Figure 3 interpretation
% Figure 3. Motion amount by activity. Walking downstairs has the highest median standard deviation at about 0.365 g. Walking and walking upstairs overlap, while the static-posture medians are about 0.0030 g for sitting, 0.0030 g for standing, and 0.0056 g for laying. Thus, the static activities are in the few-thousandths-of-a-g range.

%% Figure 4 - Gravity direction
I = imread(fullfile(resultsDir, "fig4_gravity_direction.png"));
figure("Name", "Figure 4 - Gravity direction", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Figure 4 interpretation
% Figure 4. Mean gravity direction. Laying is separated because the phone is horizontal and gravity moves toward the y and z axes. Sitting and standing keep similar gravity direction and are the hardest static pair to distinguish.

%% Explore questions
% Explore question 1 - Are the activities balanced? Mostly. Laying has 1,128 training windows (18.8%) and walking downstairs has 804 (13.4%), a 1.40 ratio. Accuracy remains useful, but class-level metrics are also reported.
% Explore question 2 - Which activities can motion amount separate? Motion separates dynamic walking activities from static postures. It does not reliably separate walking from walking upstairs, and it does not reliably separate the static postures.
% Explore question 3 - How do static postures differ in Figure 4? Laying has a different gravity orientation. Sitting and standing both keep most gravity on the x-axis and differ only modestly on y and z, so they are difficult to separate.
% Explore question 4 - What hypotheses should Phase 5 check? Hypothesis A predicts that sitting and standing are the most frequently confused pair. Hypothesis B predicts that walking upstairs is confused with walking more often than with walking downstairs because their motion amounts overlap.

%% Model
% The three models use the same subject split. H0 uses 18 simple statistics (mean and standard deviation for each raw channel), H1 uses the 561 supplied engineered features, and H2 uses the 128 x 9 raw sequences.
% H0 uses a bagged-tree ensemble as the selected model. The comparison settings also include a standardized one-nearest-neighbor model and a feedforward neural network.
% H1 uses PCA retaining 95% variance (66 components) followed by one-vs-one multiclass models. The selected H1 model is the Efficient Linear SVM.
% H2 uses z-score sequence input, a 100-unit LSTM with last-output mode, 20% dropout, and six-class output. Training used Adam, learning rate 0.001, mini-batches of 64, and 30 epochs. H2 has no Classification Learner app CV score.
settingsH0 = readtable(fullfile(resultsDir, "settings_log_H0.csv"), "TextType", "string", "VariableNamingRule", "preserve");
settingsH1 = readtable(fullfile(resultsDir, "settings_log_H1.csv"), "TextType", "string", "VariableNamingRule", "preserve");
settingsH2 = readtable(fullfile(resultsDir, "settings_log_H2.csv"), "TextType", "string", "VariableNamingRule", "preserve");
h0Summary = table(settingsH0.Variable, settingsH0.Type, settingsH0.AppCVAccuracy, settingsH0.ValSubjectAccuracy, ...
    'VariableNames', {'Model', 'Type', 'AppCV', 'Validation'});
h1Summary = table(settingsH1.Model, settingsH1.AppCVAccuracy, settingsH1.ValSubjectAccuracy, ...
    'VariableNames', {'Model', 'AppCV', 'Validation'});
h2Summary = table(settingsH2.Type, settingsH2.HiddenUnits, settingsH2.Dropout, settingsH2.InitialLearnRate, settingsH2.MaxEpochs, ...
    'VariableNames', {'Type', 'Units', 'Dropout', 'LearnRate', 'Epochs'});
disp("H0 model settings"); disp(h0Summary)
disp("H1 model settings"); disp(h1Summary)
disp("H2 training settings"); disp(h2Summary)

%% Model metrics
% H0 app-style random-window cross-validation was 96.61%, validation-subject accuracy was 87.15%, and final test accuracy was 80.49%. H1 app-style cross-validation was 97.10%, validation-subject accuracy was 94.27%, and final test accuracy was 93.42%. H2 validation-subject accuracy was 96.62% and final test accuracy was 89.85%.
metrics = readtable(fullfile(resultsDir, "metrics_phase5.csv"), "TextType", "string", "VariableNamingRule", "preserve");
metricsSummary = table(metrics.Model, metrics.AppCrossValidationAccuracy, metrics.ValidationSubjectAccuracy, metrics.TestAccuracy, ...
    'VariableNames', {'Model', 'AppCV', 'Validation', 'Test'});
disp(metricsSummary)

%% H2 training progress
I = imread(fullfile(resultsDir, "H2_training_progress.png"));
figure("Name", "H2 training progress rerun", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% H2 training progress interpretation
% H2 was selected using validation-subject accuracy, not test accuracy. The original saved network is unchanged. The following training-progress image is from scripts/p4c_H2_progress.m, a rerun with the same settings solely to regenerate the plot. It reached 96.62% validation accuracy, matching the original run, so no difference was observed. This figure does not replace results/netH2.mat and does not evaluate the test set.

%% Interpret
% The integrated metrics table separates app-style cross-validation, subject-held-out validation, and final test accuracy. H1 has the highest test accuracy, while H2 has the highest validation-subject accuracy and is the selected model under the project protocol.
perClass = readtable(fullfile(resultsDir, "per_class_metrics_phase5.csv"), "TextType", "string", "VariableNamingRule", "preserve");
perClassSummary = table(perClass.Model, perClass.Activity, perClass.Precision, perClass.Recall, perClass.F1, ...
    'VariableNames', {'Model', 'Activity', 'Precision', 'Recall', 'F1'});
disp(perClassSummary)

%% H0 confusion chart
I = imread(fullfile(resultsDir, "confusion_phase5_H0.png"));
figure("Name", "H0 confusion chart", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% H0 confusion chart interpretation
% The H0 confusion chart is included to show the baseline error pattern. It is displayed on its own page for legibility.

%% H1 confusion chart
I = imread(fullfile(resultsDir, "confusion_phase5_H1.png"));
figure("Name", "H1 confusion chart", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% H1 confusion chart interpretation
% The H1 confusion chart shows the engineered-feature model's test-set error pattern. It is displayed on its own page for legibility.

%% H2 confusion chart
I = imread(fullfile(resultsDir, "confusion_phase5_H2.png"));
figure("Name", "H2 confusion chart", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% H2 confusion chart interpretation
% The selected H2 model's largest errors are sitting predicted as standing (180 windows), walking predicted as walking downstairs (31), and standing predicted as sitting (28). Hypothesis A is supported. Hypothesis B is not supported by the final confusion counts.

%% Validation strategy
% H0 has a 9.46-point app-CV-to-validation gap and H1 has a 2.83-point gap. Random-window cross-validation is optimistic because overlapping windows from the same subject can occur in different folds; subject-held-out validation and test evaluation better represent performance on new people.
validationStrategy = readtable(fullfile(resultsDir, "p5_step5_validation_strategy.csv"), "TextType", "string", "VariableNamingRule", "preserve");
validationSummary = table(validationStrategy.Model, validationStrategy.AppCrossValidationAccuracy, validationStrategy.ValidationSubjectAccuracy, validationStrategy.TestAccuracy, validationStrategy.AppToValidationGap, ...
    'VariableNames', {'Model', 'AppCV', 'Validation', 'Test', 'Gap'});
disp(validationSummary)

%% Validation strategy comparison
I = imread(fullfile(resultsDir, "p5_step5_validation_strategy.png"));
figure("Name", "Validation strategy comparison", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Validation strategy comparison interpretation
% The validation-strategy chart compares app-style cross-validation with subject-held-out validation and final test accuracy. It is displayed on its own page for legibility.

%% Per-subject results
% For the selected H2 model, accuracy ranges from 64.63% for subject 10 to 100.00% for subject 24. This 35.37-point spread supports cautious interpretation of differences on only nine test subjects.
perSubject = readtable(fullfile(resultsDir, "p5_step4_per_subject.csv"), "TextType", "string", "VariableNamingRule", "preserve");
perSubjectSummary = table(perSubject.Subject, perSubject.Windows, perSubject.Correct, perSubject.Errors, perSubject.AccuracyPct, ...
    'VariableNames', {'Subject', 'Windows', 'Correct', 'Errors', 'AccuracyPct'});
disp(perSubjectSummary)

%% Per-subject accuracy
I = imread(fullfile(resultsDir, "p5_step4_per_subject.png"));
figure("Name", "Per-subject accuracy", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Per-subject accuracy interpretation
% The per-subject accuracy chart makes the spread across the nine test subjects visible. It is displayed on its own page for legibility.

%% Error examples
% The saved examples provide concrete instances of the dominant confusion patterns and complement the aggregate confusion charts. Only the identifying fields are shown below so that the table remains within the page width.
errorExamples = readtable(fullfile(resultsDir, "error_examples_phase5.csv"), "TextType", "string", "VariableNamingRule", "preserve");
errorSummary = table(errorExamples.MisclassifiedRow, errorExamples.MisclassifiedSubject, errorExamples.TrueActivity, errorExamples.PredictedActivity, ...
    'VariableNames', {'MisclassifiedRow', 'Subject', 'True', 'Predicted'});
disp(errorSummary)

%% Error examples figure
I = imread(fullfile(resultsDir, "error_examples_phase5.png"));
figure("Name", "Error examples", "Color", "white", "Position", [100 100 2500 2000]);
image(I); axis image off; set(gca, "Position", [0 0 1 1])

%% Error examples figure interpretation
% The error-example figure shows representative raw-signal windows for the dominant confusion pattern. It is displayed on its own page for legibility.

%% Interpretation
% Research question 1 - Which model is best? H1 has the highest final test accuracy at 93.42%, compared with 80.49% for H0 and 89.85% for H2. H2 is selected because its validation-subject accuracy is highest at 96.62%.
% Research question 2 - What errors matter most? Sitting versus standing is the dominant error, consistent with their similar motion and gravity-direction patterns. Walking and walking-downstairs errors are the next important dynamic confusion.
% Research question 3 - Which validation strategy is trustworthy? Subject-held-out validation is more informative for generalization to new people. Random-window CV can be optimistic because overlapping windows from one subject are distributed across folds.
% Limitations. The dataset contains scripted activities from young adults, uses a waist-mounted phone, and has only nine provider test subjects. The comparison uses one fixed subject split, and H1 relies on engineered features designed by the dataset authors. Results may vary across participants, phone placement, and random training runs.

%% References
% 1. UCI Machine Learning Repository, Human Activity Recognition Using Smartphones, dataset 240: https://archive.ics.uci.edu/dataset/240
% 2. D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, A Public Domain Dataset for Human Activity Recognition Using Smartphones, ESANN, 2013.
% 3. MathWorks, Classification Learner App, MATLAB documentation: https://www.mathworks.com/help/stats/classificationlearner-app.html
% 4. MathWorks, trainnet, Deep Learning Toolbox documentation: https://www.mathworks.com/help/deeplearning/ref/trainnet.html
% 5. MathWorks, readtable, MATLAB documentation: https://www.mathworks.com/help/matlab/ref/readtable.html
% 6. MathWorks, export, MATLAB Live Editor documentation: https://www.mathworks.com/help/matlab/ref/matlab.internal.liveeditor.openandconvert.html
% Project supporting scripts are in scripts/; results/split.mat and the saved figures are in results/. The dataset and saved network file are not included as submission deliverables, consistent with the handout.
