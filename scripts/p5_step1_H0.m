% CpE-IPC 311 Final Project - Phase 5, Step 1: Compute the metrics for H0
% Human Activity Recognition from Smartphone Sensors
% Owner: Role 3 (Data Analyst). Reviewer: Role 1 (Project Lead).
%
% This script uses the finalized H0 test predictions from Phase 4. It does
% not retrain the model, select settings, or run the model again on the test
% set. It computes the quantities required for the H0 row of Table 10 and
% exports the per-class metrics and ordered confusion matrix for the report.
rng(311);                                   % persistent rule: repeatable randomness

%% 1. Locate the project and load the saved H0 outputs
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

required = ["phase2_data.mat" "h0_tables.mat" "yfitH0.mat" "settings_log_H0.csv"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));

P = load(fullfile(resDir, "phase2_data.mat"), "YTest");
H0 = load(fullfile(resDir, "h0_tables.mat"), "T0test");
F = load(fullfile(resDir, "yfitH0.mat"), "yfitH0");
YTest = P.YTest(:);
T0test = H0.T0test;
yfitH0 = F.yfitH0(:);

assert(height(T0test) == numel(YTest), "T0test and YTest have different lengths.");
assert(numel(yfitH0) == numel(YTest), "yfitH0 and YTest have different lengths.");
assert(iscategorical(YTest) && iscategorical(yfitH0), "Labels and predictions must be categorical.");
classNames = categories(YTest);
yfitH0 = categorical(string(yfitH0), classNames);
assert(~any(isundefined(yfitH0)), "yfitH0 contains labels outside the YTest class order.");

%% 2. Confusion matrix and per-class metrics
% Rows are true activities and columns are predicted activities.
[C, order] = confusionmat(YTest, yfitH0, Order=classNames);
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

testAccuracy = mean(yfitH0 == YTest);
macroRecall = mean(recall);
macroF1 = mean(f1);
settingsLog = readtable(fullfile(resDir, "settings_log_H0.csv"));
selected = settingsLog(settingsLog.Selected == 1, :);
assert(height(selected) == 1, "settings_log_H0.csv must contain one selected model.");
% The settings log stores these two values as percentages; normalize all
% exported metric fields to fractions, matching metrics_H2.csv.
validationSubjectAccuracy = selected.ValSubjectAccuracy / 100;
appCrossValidationAccuracy = selected.AppCVAccuracy / 100;

metricsH0 = table("H0: simple statistics", appCrossValidationAccuracy, ...
    validationSubjectAccuracy, testAccuracy, macroRecall, macroF1, ...
    VariableNames=["Model" "AppCrossValidationAccuracy" ...
    "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);

fprintf("H0 test windows: %d | test accuracy: %.2f%%\n", numel(YTest), 100*testAccuracy);
fprintf("H0 macro recall: %.2f%% | macro F1: %.2f%%\n", 100*macroRecall, 100*macroF1);
fprintf("H0 validation-subject accuracy: %.2f%%\n", 100*validationSubjectAccuracy);

%% 3. Save the H0 Step 1 handoff files
writetable(metricsH0, fullfile(resDir, "metrics_H0.csv"));
writetable(perClass, fullfile(resDir, "per_class_metrics_H0.csv"));
writematrix(C, fullfile(resDir, "confusion_phase5_H0.csv"));
save(fullfile(resDir, "p5_step1_H0.mat"), "metricsH0", "perClass", "C", ...
    "classNames", "testAccuracy", "macroRecall", "macroF1", ...
    "validationSubjectAccuracy", "appCrossValidationAccuracy");
fprintf("Saved metrics_H0.csv, per_class_metrics_H0.csv, confusion_phase5_H0.csv, and p5_step1_H0.mat.\n");

%% 4. Short evidence for the Phase 3 hypotheses
E = C - diag(diag(C));
[nWrong, k] = max(E, [], "all", "linear");
[i, j] = ind2sub(size(E), k);
[~, worst] = sort(f1);
fprintf("Most common H0 confusion: %s predicted as %s (%d windows).\n", ...
    string(order(i)), string(order(j)), nWrong);
fprintf("Lowest H0 F1: %s (%.3f), then %s (%.3f).\n", ...
    string(order(worst(1))), f1(worst(1)), string(order(worst(2))), f1(worst(2)));
