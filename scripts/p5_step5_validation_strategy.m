% CpE-IPC 311 Final Project - Phase 5, Step 5: Compare validation strategies
% Human Activity Recognition from Smartphone Sensors
% Owner: Role 5 (Deep Learning Modeler). Reviewer: Role 2 (Data Engineer).
%
% Section 10, Step 5 requires a side-by-side comparison of the first three
% columns of Table 10 for H0 and H1: random-window app cross-validation,
% subject-held-out validation accuracy, and final test accuracy. H2 is not
% included because it has no Classification Learner app cross-validation.
% This script only reads finalized results; it does not retrain or predict.
rng(311);                                   % persistent rule: repeatable randomness

%% 1. Locate the project and load the completed metrics table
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

required = ["metrics_phase5.csv" "settings_log_H0.csv" "settings_log_H1.csv"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));

metrics = readtable(fullfile(resDir, "metrics_phase5.csv"), TextType="string");
codes = ["H0: simple statistics" "H1: engineered features"];
comparison = metrics(ismember(metrics.Model, codes), ...
    ["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy"]);
assert(height(comparison) == 2, "Expected exactly H0 and H1 rows in metrics_phase5.csv.");
comparison = comparison([find(comparison.Model == codes(1)); find(comparison.Model == codes(2))], :);
assert(all(isfinite(comparison{:, 2:end}), "all"), "H0/H1 comparison contains missing values.");

comparison.AppToValidationGap = comparison.AppCrossValidationAccuracy - comparison.ValidationSubjectAccuracy;
comparison.ValidationToTestGap = comparison.ValidationSubjectAccuracy - comparison.TestAccuracy;
disp(comparison);

%% 2. Plot the three required accuracies for H0 and H1
plotData = comparison{:, 2:4};
f = figure("Visible", "off", Position=[100 100 1000 600]);
b = bar(categorical(comparison.Model), plotData, "grouped");
b(1).DisplayName = "App cross-validation";
b(2).DisplayName = "Validation subjects";
b(3).DisplayName = "Test subjects";
for k = 1:numel(b)
    labels = compose("%.1f", b(k).YData);
    text(b(k).XEndPoints, b(k).YEndPoints + 1, labels, ...
        "HorizontalAlignment", "center", "FontSize", 10);
end
ylim([0 105]);
ylabel("Accuracy (%)");
xlabel("Model");
title("Validation-strategy comparison: H0 and H1");
legend("Location", "southoutside", "Orientation", "horizontal");
grid on;
exportgraphics(f, fullfile(resDir, "p5_step5_validation_strategy.png"), Resolution=200);
close(f);

%% 3. Write the evidence and explanation for the report
appGapH0 = comparison.AppToValidationGap(1);
appGapH1 = comparison.AppToValidationGap(2);
valTestGapH0 = comparison.ValidationToTestGap(1);
valTestGapH1 = comparison.ValidationToTestGap(2);
lines = [
    "# Phase 5 Step 5: Validation-strategy comparison";
    "";
    sprintf("H0 app cross-validation is %.2f%%, validation-subject accuracy is %.2f%%, and test accuracy is %.2f%%.", ...
        comparison.AppCrossValidationAccuracy(1), comparison.ValidationSubjectAccuracy(1), comparison.TestAccuracy(1));
    sprintf("H1 app cross-validation is %.2f%%, validation-subject accuracy is %.2f%%, and test accuracy is %.2f%%.", ...
        comparison.AppCrossValidationAccuracy(2), comparison.ValidationSubjectAccuracy(2), comparison.TestAccuracy(2));
    "";
    sprintf("The app-to-validation gap is %.2f percentage points for H0 and %.2f points for H1.", appGapH0, appGapH1);
    sprintf("The validation-to-test gap is %.2f percentage points for H0 and %.2f points for H1.", valTestGapH0, valTestGapH1);
    "";
    "The app cross-validation score is optimistic for performance on new people because it randomly splits windows while overlapping windows from the same subject remain in both folds. Consecutive windows overlap by 50%, so the folds can contain highly similar windows from the same person. The subject-held-out validation and test scores are the appropriate estimates for generalization to unseen subjects.";
    "";
    "H2 is omitted from this comparison because it was trained with trainnet rather than the Classification Learner app, so an app cross-validation accuracy is not applicable.";
    ];
writelines(lines, fullfile(resDir, "p5_step5_validation_strategy.md"));
writetable(comparison, fullfile(resDir, "p5_step5_validation_strategy.csv"));
save(fullfile(resDir, "p5_step5_validation_strategy.mat"), "comparison", ...
    "appGapH0", "appGapH1", "valTestGapH0", "valTestGapH1");
fprintf("Saved p5_step5_validation_strategy.png, .csv, .md, and .mat.\n");
