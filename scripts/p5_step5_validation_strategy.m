%[text] # CpE-IPC 311 Final Project - Phase 5, Step 5: Compare Validation Strategies
%[text] Human Activity Recognition from Smartphone Sensors
%[text] Owner: Role 5 (Deep Learning Modeler). Reviewer: Role 2 (Data Engineer).
%[text] This step compares, for H0 and H1, the first three columns of Table 10: random-window app cross-validation, subject-held-out validation accuracy, and final test accuracy. H2 is not part of the comparison because it has no app cross-validation (it was trained with `trainnet`). Its validation and test accuracies are used only for a ranking note.
%[text] Inputs (nothing is retrained and no model is run on the test set here):
%[text] - `results/metrics_phase5.csv` (from `p5_interpret.m`)
%[text] - `results/settings_log_H0.csv`, `results/settings_log_H1.csv` (app CV and validation values, used as a cross-check)
%[text] - `results/table10_step1.csv` (from Step 1, used as a cross-check) \
%[text] Outputs: `results/p5_step5_validation_strategy.png`, `results/p5_step5_validation_strategy.csv`, `results/p5_step5_validation_strategy.md`, `results/p5_step5_validation_strategy.mat`, and `results/p5_step5_audit.csv` for the Project Lead.
rng(311);                                   % persistent rule: repeatable randomness
audit = table(strings(0,1), strings(0,1), VariableNames=["Check" "Result"]);
%%
%[text] ## 1. Locate the project and check that every input exists
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if strlength(string(scriptPath)) > 0 && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    here = fileparts(scriptPath);
else
    here = pwd;
end
[~, folderName] = fileparts(here);
if strcmpi(folderName, "scripts")
    root = fileparts(here);
elseif strcmpi(folderName, "report")
root = fileparts(here);
else
    root = here;
end
resDir = fullfile(root, "results");

required = ["metrics_phase5.csv" "settings_log_H0.csv" "settings_log_H1.csv"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));
table10Path = fullfile(resDir, "table10_step1.csv");
hasTable10 = isfile(table10Path);
fprintf("Optional cross-check file table10_step1.csv present: %s\n", string(hasTable10));
%%
%[text] ## 2. Load the three Table 10 columns
%[text] Rows are matched by the model code (`H0`, `H1`, `H2`), as in Step 2, so the exact spelling of the model name does not matter.
metrics = readtable(fullfile(resDir, "metrics_phase5.csv"), TextType="string");
needCols = ["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy"];
audit = addCheck(audit, "metrics_phase5.csv has the required columns", ...
                 all(ismember(needCols, string(metrics.Properties.VariableNames))));

codes = ["H0" "H1" "H2"];
rowIdx = zeros(1, 3);
for k = 1:3
    r = find(startsWith(metrics.Model, codes(k)));
    audit = addCheck(audit, codes(k) + " has exactly one row in metrics_phase5.csv", numel(r) == 1);
    rowIdx(k) = r;
end

comparison = metrics(rowIdx(1:2), needCols);      % H0 then H1
h2row = metrics(rowIdx(3), needCols);
audit = addCheck(audit, "H0 and H1 have finite values in all three columns", ...
                 all(isfinite(comparison{:, 2:end}), "all"));
audit = addCheck(audit, "Values are percentages (0 to 100), not fractions", ...
                 all(comparison{:, 2:end} > 1.5, "all") && all(comparison{:, 2:end} <= 100, "all"));
audit = addCheck(audit, "H2 has no app cross-validation (n/a) but has validation and test values", ...
                 isnan(h2row.AppCrossValidationAccuracy) && ...
                 all(isfinite([h2row.ValidationSubjectAccuracy h2row.TestAccuracy])));

comparison.AppToValidationGap  = comparison.AppCrossValidationAccuracy - comparison.ValidationSubjectAccuracy;
comparison.ValidationToTestGap = comparison.ValidationSubjectAccuracy - comparison.TestAccuracy;
disp(comparison);
%%
%[text] ## 3. Cross-check against the settings logs and Step 1
%[text] Any mismatch stops the script. The selected H0 model is the row flagged `Selected`; the H1 model is the row with the highest validation-subject accuracy.
L0 = readtable(fullfile(resDir, "settings_log_H0.csv"), TextType="string");
L1 = readtable(fullfile(resDir, "settings_log_H1.csv"), TextType="string");
sel = L0.Selected;
if ~islogical(sel), sel = ismember(lower(string(sel)), ["true" "1"]); end
audit = addCheck(audit, "settings_log_H0.csv has exactly one selected model", nnz(sel) == 1);
sel0 = L0(sel, :);
[~, i1] = max(L1.ValSubjectAccuracy);
sel1 = L1(i1, :);

tol = 1e-3;
audit = addCheck(audit, "H0 app CV and validation accuracy match settings_log_H0.csv", ...
                 abs(comparison.AppCrossValidationAccuracy(1) - sel0.AppCVAccuracy) < tol && ...
                 abs(comparison.ValidationSubjectAccuracy(1) - sel0.ValSubjectAccuracy) < tol);
audit = addCheck(audit, "H1 app CV and validation accuracy match settings_log_H1.csv", ...
                 abs(comparison.AppCrossValidationAccuracy(2) - sel1.AppCVAccuracy) < tol && ...
                 abs(comparison.ValidationSubjectAccuracy(2) - sel1.ValSubjectAccuracy) < tol);

if hasTable10
    T10 = readtable(table10Path, TextType="string");
    for k = 1:2
        r = T10(startsWith(T10.Model, codes(k)), :);
        audit = addCheck(audit, codes(k) + " has exactly one row in table10_step1.csv", height(r) == 1);
        audit = addCheck(audit, codes(k) + " test accuracy matches table10_step1.csv", ...
                         abs(comparison.TestAccuracy(k) - r.Test_pct) < 1e-6);
    end
else
    fprintf("Skipped table10_step1.csv cross-check; the comparison uses metrics_phase5.csv.\n");
end
fprintf("All cross-checks passed.\n");
%%
%[text] ## 4. Bar chart of the three accuracies for H0 and H1
f = figure(Position=[100 100 2500 1600]);
plotData = comparison{:, 2:4};
b = bar(categorical(comparison.Model), plotData, "grouped");
b(1).DisplayName = "App cross-validation";
b(2).DisplayName = "Validation subjects";
b(3).DisplayName = "Test subjects";
hold on
for k = 1:numel(b)
    barLabels = compose("%.1f", b(k).YData);
    text(b(k).XEndPoints, b(k).YEndPoints + 1, barLabels, ...
HorizontalAlignment="center", FontSize=18);
end
hold off
ylim([0 105]); grid on
ylabel("Accuracy (%)"); xlabel("Model");
title("Validation-strategy comparison: H0 and H1");
legend(b, Location="southoutside", Orientation="horizontal");
set(findall(f, "-property", "FontSize"), "FontSize", 22);
exportgraphics(f, fullfile(resDir, "p5_step5_validation_strategy.png"), Resolution=600);
%[text] **Figure (validation strategies).** For H0 and H1: accuracy from random-window cross-validation in the app, accuracy on the 4 validation subjects, and accuracy on the 9 test subjects.
%%
%[text] ## 5. Gaps and rankings
%[text] The gaps are computed from the table above. The ranking note uses all three models, because H2 has validation and test values.
appGapH0     = comparison.AppToValidationGap(1);
appGapH1     = comparison.AppToValidationGap(2);
valTestGapH0 = comparison.ValidationToTestGap(1);
valTestGapH1 = comparison.ValidationToTestGap(2);

valAll  = [comparison.ValidationSubjectAccuracy; h2row.ValidationSubjectAccuracy];
testAll = [comparison.TestAccuracy; h2row.TestAccuracy];
[~, rankVal]  = sort(valAll,  "descend");
[~, rankTest] = sort(testAll, "descend");
rankingsDiffer = ~isequal(rankVal, rankTest);
rankValText  = strjoin(codes(rankVal), " > ");
rankTestText = strjoin(codes(rankTest), " > ");
fprintf("Ranking by validation-subject accuracy: %s\n", rankValText);
fprintf("Ranking by test accuracy:               %s\n", rankTestText);
fprintf("App-to-validation gap: H0 %.2f, H1 %.2f points\n", appGapH0, appGapH1);
fprintf("Validation-to-test gap: H0 %.2f, H1 %.2f points\n", valTestGapH0, valTestGapH1);
%%
%[text] ## 6. Evidence for the report
%[text] These sentences are generated from the results above and saved in `results/p5_step5_validation_strategy.md`.
if appGapH0 > appGapH1
    larger = "H0"; smaller = "H1"; gapLarge = appGapH0; gapSmall = appGapH1;
else
    larger = "H1"; smaller = "H0"; gapLarge = appGapH1; gapSmall = appGapH0;
end

lineH0 = sprintf("H0: app cross-validation %.2f%%, validation-subject accuracy %.2f%%, test accuracy %.2f%%.", ...
    comparison.AppCrossValidationAccuracy(1), comparison.ValidationSubjectAccuracy(1), comparison.TestAccuracy(1));
lineH1 = sprintf("H1: app cross-validation %.2f%%, validation-subject accuracy %.2f%%, test accuracy %.2f%%.", ...
    comparison.AppCrossValidationAccuracy(2), comparison.ValidationSubjectAccuracy(2), comparison.TestAccuracy(2));
lineGap1 = sprintf("The app-to-validation gap is %.2f percentage points for H0 and %.2f points for H1. The random-window score overstates the subject-held-out score more for %s (%.2f points) than for %s (%.2f points).", ...
    appGapH0, appGapH1, larger, gapLarge, smaller, gapSmall);
lineGap2 = sprintf("The validation-to-test gap is %.2f percentage points for H0 and %.2f points for H1.", ...
    valTestGapH0, valTestGapH1);
if rankingsDiffer
    lineRank = sprintf("The ranking by validation-subject accuracy (%s) differs from the ranking by test accuracy (%s). With only 4 validation subjects, the validation score is a noisy guide.", ...
        rankValText, rankTestText);
else
    lineRank = sprintf("The ranking by validation-subject accuracy and the ranking by test accuracy agree (%s).", rankValText);
end
lineWhy = "A likely reason for the app-to-validation gap is that the app cross-validation splits windows at random. Consecutive windows overlap by 50%, so folds can contain nearly identical windows from the same person, which makes the score optimistic for new people. This step does not test that reason. The subject-held-out validation and test scores measure generalization to unseen subjects and are the appropriate estimates for that purpose.";
lineNoisy = "The subject-held-out scores are better than app cross-validation, but they are not exact. The validation score comes from only 4 subjects, and the selected model is the one with the highest validation score among the candidates, which makes that score slightly optimistic. The validation-to-test gap mixes model error with differences between the two groups of people, so it should not be over-interpreted. The test set has only 9 subjects.";
lineH2 = "H2 is omitted from the comparison because it was trained with trainnet rather than the Classification Learner app, so an app cross-validation accuracy is not applicable.";
discH0 = sprintf("H0 app cross-validation (%.2f%%) was computed by a 5-fold cvpartition loop in p4a_H0.m, not read from the Classification Learner app. It uses the same random-window 5-fold design as the app.", ...
    comparison.AppCrossValidationAccuracy(1));
discH1 = sprintf("H1 app cross-validation (%.2f%%) was transcribed from the Classification Learner model list into p4b_H1.m. Re-verify it against the app before submission.", ...
    comparison.AppCrossValidationAccuracy(2));
discRuns = "Each model was trained once on one split, so there is no estimate of run-to-run variability.";

mdLines = ["# Phase 5 Step 5: Validation-strategy comparison"; ""; lineH0; lineH1; ""; ...
           lineGap1; lineGap2; ""; lineWhy; ""; lineNoisy; lineRank; ""; lineH2; ""; ...
           "## Disclosures"; ""; "- " + discH0; "- " + discH1; "- " + discRuns];
writelines(mdLines, fullfile(resDir, "p5_step5_validation_strategy.md"));
fprintf("%s\n", mdLines);
%%
%[text] ## 7. Save the results for the Project Lead
writetable(comparison, fullfile(resDir, "p5_step5_validation_strategy.csv"));
save(fullfile(resDir, "p5_step5_validation_strategy.mat"), "comparison", ...
     "appGapH0", "appGapH1", "valTestGapH0", "valTestGapH1", "rankVal", "rankTest", "codes");
writetable(audit, fullfile(resDir, "p5_step5_audit.csv"));
fprintf("Saved in results/:\n  p5_step5_validation_strategy.png\n  p5_step5_validation_strategy.csv\n" + ...
        "  p5_step5_validation_strategy.md\n  p5_step5_validation_strategy.mat\n  p5_step5_audit.csv\n");
%%
%[text] ## 8. Audit summary
disp(audit);
fprintf("%d of %d checks passed.\n", sum(audit.Result == "pass"), height(audit));
%%
%[text] ## 9. Discussion (for the report)
%[text] **Random-window cross-validation versus subject-held-out validation.** H0 scored 96.61% in the app-style cross-validation but 87.15% on the 4 validation subjects, a gap of about 9.5 points. H1 scored 97.10% and 94.27%, a gap of about 2.8 points. The random-window score is therefore the most optimistic estimate of performance on new people, and it is more optimistic for H0 than for H1. A likely reason is that consecutive windows overlap by 50%, so random folds place nearly identical windows from the same person in both training and test folds. This step does not test that reason.
%[text] **Validation versus test.** H0 dropped from 87.15% on the validation subjects to 80.49% on the test subjects (about 6.7 points), while H1 dropped from 94.27% to 93.42% (about 0.9 points). Both of these are subject-held-out estimates, so the drop is not caused by window overlap. It is more likely to reflect that different groups of people were used: 4 validation subjects and 9 test subjects. Step 4 shows that accuracy varies strongly between test subjects, so this gap should not be over-interpreted.
%[text] **Model selection.** The validation ranking (H2 > H1 > H0) differs from the test ranking (H1 > H2 > H0). With only 4 validation subjects, the validation score is a noisy selector. Step 2 judges whether the test differences are large enough to claim that one model is better.
%[text] **Disclosures.** The H0 app cross-validation was computed in code with 5-fold `cvpartition`, not read from the Classification Learner app. The H1 app cross-validation was transcribed from the app and should be re-verified. H2 has no app cross-validation.
%%
%[text] ## Local functions (must stay at the end of the script)
function audit = addCheck(audit, description, condition)
    condition = all(condition(:));
    assert(condition, "Check failed: %s", description);
    audit = [audit; table(string(description), "pass", VariableNames=["Check" "Result"])];
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%---
