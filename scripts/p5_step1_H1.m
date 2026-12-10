% CpE-IPC 311 Final Project - Phase 5, Step 1: Compute the metrics for H1
% Human Activity Recognition from Smartphone Sensors
% Owner: Role 4 (Classical ML Modeler). Reviewer: Role 3 (Data Analyst).
%
% This script uses the finalized H1 test predictions from Phase 4. It does
% not retrain the classifier, select settings using the test set, or predict
% the test set again. It computes the H1 row of Table 10 and the complete
% per-class metric handoff required for Phase 5.
rng(311);                                   % persistent rule: repeatable randomness

%% 1. Locate the project and load the saved H1 outputs
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if ~isempty(scriptPath) && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    here = fileparts(scriptPath);
else
    here = pwd;
end
[~, folderName] = fileparts(here);
if strcmpi(folderName, "scripts")
    root = fileparts(here);
else
    root = here;
end
resDir = fullfile(root, "results");

required = ["h1_tables.mat" "yfitH1.mat" "settings_log_H1.csv"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));

H1 = load(fullfile(resDir, "h1_tables.mat"), "T1test");
F = load(fullfile(resDir, "yfitH1.mat"), "yfitH1");
T1test = H1.T1test;
YTest = T1test.Activity(:);
yfitH1 = F.yfitH1(:);

assert(height(T1test) == numel(YTest), "T1test and its labels have different lengths.");
assert(numel(yfitH1) == numel(YTest), "yfitH1 and YTest have different lengths.");
assert(iscategorical(YTest) && iscategorical(yfitH1), "Labels and predictions must be categorical.");
classNames = categories(YTest);
yfitH1 = categorical(string(yfitH1), classNames);
assert(~any(isundefined(yfitH1)), "yfitH1 contains labels outside the YTest class order.");

%% 2. Confusion matrix and per-class metrics
% Rows are true activities and columns are predicted activities.
[C, order] = confusionmat(YTest, yfitH1, Order=classNames);
assert(sum(C, "all") == numel(YTest), "Confusion matrix does not count every test window.");
TP = diag(C);
FP = sum(C, 1)' - TP;
FN = sum(C, 2) - TP;
precision = TP ./ (TP + FP);
recall = TP ./ (TP + FN);
f1 = 2 * precision .* recall ./ (precision + recall);
precision(isnan(precision)) = 0;
recall(isnan(recall)) = 0;
f1(isnan(f1)) = 0;

perClass = table(string(order), TP, FP, FN, precision, recall, f1, ...
    VariableNames=["Activity" "TP" "FP" "FN" "Precision" "Recall" "F1"]);
disp(perClass);

%% 3. Read the selected H1 model settings
% H1's settings log has one row per trained candidate; selection is by
% validation-subject accuracy, never by the test-set result.
settingsLog = readtable(fullfile(resDir, "settings_log_H1.csv"), TextType="string");
[~, bestIdx] = max(settingsLog.ValSubjectAccuracy);
selected = settingsLog(bestIdx, :);
assert(height(selected) == 1, "settings_log_H1.csv must contain a selected model.");
appCrossValidationAccuracy = selected.AppCVAccuracy / 100;
validationSubjectAccuracy = selected.ValSubjectAccuracy / 100;

testAccuracy = mean(yfitH1 == YTest);
macroRecall = mean(recall);
macroF1 = mean(f1);
metricsH1 = table("H1: engineered features", appCrossValidationAccuracy, ...
    validationSubjectAccuracy, testAccuracy, macroRecall, macroF1, ...
    VariableNames=["Model" "AppCrossValidationAccuracy" ...
    "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);

fprintf("Selected H1 model: %s\n", selected.Model);
fprintf("H1 test windows: %d | test accuracy: %.2f%%\n", numel(YTest), 100*testAccuracy);
fprintf("H1 macro recall: %.2f%% | macro F1: %.2f%%\n", 100*macroRecall, 100*macroF1);
fprintf("H1 validation-subject accuracy: %.2f%%\n", 100*validationSubjectAccuracy);

%% 4. Save the H1 Step 1 handoff files
writetable(metricsH1, fullfile(resDir, "metrics_H1.csv"));
writetable(perClass, fullfile(resDir, "per_class_metrics_H1.csv"));
writematrix(C, fullfile(resDir, "confusion_phase5_H1.csv"));
save(fullfile(resDir, "p5_step1_H1.mat"), "metricsH1", "perClass", "C", ...
    "classNames", "testAccuracy", "macroRecall", "macroF1", ...
    "validationSubjectAccuracy", "appCrossValidationAccuracy", ...
    "selected");
fprintf("Saved metrics_H1.csv, per_class_metrics_H1.csv, confusion_phase5_H1.csv, and p5_step1_H1.mat.\n");

%% 5. Short evidence for the Phase 5 discussion
E = C - diag(diag(C));
[nWrong, k] = max(E, [], "all", "linear");
[i, j] = ind2sub(size(E), k);
[~, worst] = sort(f1);
fprintf("Most common H1 confusion: %s predicted as %s (%d windows).\n", ...
    string(order(i)), string(order(j)), nWrong);
fprintf("Lowest H1 F1: %s (%.3f), then %s (%.3f).\n", ...
    string(order(worst(1))), f1(worst(1)), string(order(worst(2))), f1(worst(2)));
