% CpE-IPC 311 Phase 5: iNterpret
% Role 1: integrated metrics, comparisons, research questions, limitations.
% Role 3: H0 metrics contribution and validation-strategy comparison.
% Uses the finalized test predictions from H0, H1, and H2 exactly once.
rng(311);

%% Locate project and load finalized predictions
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if ~isempty(scriptPath) && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    root = fileparts(fileparts(scriptPath));
else
    root = pwd;   % portable fallback: walk up to the folder that holds results/
    while ~isfolder(fullfile(root, "results")) && ~strcmp(root, fileparts(root)), root = fileparts(root); end
end
if endsWith(string(root), "\report", IgnoreCase=true)
    root = fileparts(root);
end
sourceRes = fullfile(root, "results");
resOverride = getenv("P5_OUTPUT_DIR");
if isempty(resOverride), resDir = sourceRes; else, resDir = string(resOverride); end

P = load(fullfile(sourceRes, "phase2_data.mat"), "XTest", "YTest", "subjTest");
YTest = P.YTest(:); XTest = P.XTest; subjTest = P.subjTest(:);
H0 = load(fullfile(sourceRes, "h0_tables.mat"), "T0test");
H1 = load(fullfile(sourceRes, "h1_tables.mat"), "T1test");
yfitH0 = load(fullfile(sourceRes, "yfitH0.mat"), "yfitH0").yfitH0(:);
yfitH1 = load(fullfile(sourceRes, "yfitH1.mat"), "yfitH1").yfitH1(:);
yfitH2 = load(fullfile(sourceRes, "yfitH2.mat"), "yfitH2").yfitH2(:);
assert(numel(yfitH0)==numel(YTest) && numel(yfitH1)==numel(YTest) && numel(yfitH2)==numel(YTest), ...
    "All prediction vectors must match the test set.");
classNames = categories(YTest);
orderCat = categorical(classNames, classNames);

%% Metrics table for all three models
L0 = readtable(fullfile(sourceRes, "settings_log_H0.csv"), TextType="string");
L1 = readtable(fullfile(sourceRes, "settings_log_H1.csv"), TextType="string");
L2 = readtable(fullfile(sourceRes, "metrics_H2.csv"), TextType="string");
r0 = L0(L0.Selected == 1, :); assert(height(r0)==1, "H0 selected model not found.");
[~,i1] = max(L1.ValSubjectAccuracy); r1 = L1(i1,:);

[metricsH0, pc0, C0] = modelMetrics("H0: simple statistics", yfitH0, YTest, orderCat, ...
    r0.AppCVAccuracy, r0.ValSubjectAccuracy);
[metricsH1, pc1, C1] = modelMetrics("H1: engineered features", yfitH1, YTest, orderCat, ...
    r1.AppCVAccuracy, r1.ValSubjectAccuracy);
[metricsH2, pc2, C2] = modelMetrics("H2: LSTM", yfitH2, YTest, orderCat, ...
    100*toNumber(L2.AppCrossValidationAccuracy(1)), 100*toNumber(L2.ValidationSubjectAccuracy(1)));
metrics = [metricsH0; metricsH1; metricsH2];
writetable(metrics, fullfile(resDir, "metrics_phase5.csv"));
perClass = [pc0; pc1; pc2];
writetable(perClass, fullfile(resDir, "per_class_metrics_phase5.csv"));

%% Validation strategy comparison and model selection
comparison = metrics(:, ["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy"]);
writetable(comparison, fullfile(resDir, "validation_strategy_comparison.csv"));
[~, bestIdx] = max(metrics.ValidationSubjectAccuracy);
bestModel = metrics.Model(bestIdx);
predictions = {yfitH0, yfitH1, yfitH2};
bestPred = predictions{bestIdx};

%% Confusion matrices for every model
confusionTables = {C0,C1,C2};
modelCodes = ["H0" "H1" "H2"];
for k = 1:3
    writematrix(confusionTables{k}, fullfile(resDir, "confusion_phase5_" + modelCodes(k) + ".csv"));
    if usejava("desktop")
        f = figure("Visible","off", Position=[100 100 2500 1800]);
        % R2026a does not support an Order name-value for confusionchart.
        % Pass the already ordered confusion matrix and class labels instead.
        confusionchart(confusionTables{k}, classNames, ...
            Title=metrics.Model(k) + " test-set confusion matrix", ...
            RowSummary="row-normalized", ColumnSummary="column-normalized");
        set(findall(f, "-property", "FontSize"), "FontSize", 22);
        exportgraphics(f, fullfile(resDir, "confusion_phase5_" + modelCodes(k) + ".png"), Resolution=600);
        close(f);
    end
end

%% Best-model top confusions and per-subject analysis
offDiag = bestPred ~= YTest;
[rr, cc] = find(confusionTables{bestIdx} .* ~eye(numel(classNames)));
counts = arrayfun(@(r,c) confusionTables{bestIdx}(r,c), rr, cc);
[counts, ix] = sort(counts, "descend"); rr = rr(ix); cc = cc(ix);
nTop = min(3, numel(counts));
topConfusions = table(string(classNames(rr(1:nTop))), string(classNames(cc(1:nTop))), counts(1:nTop), ...
    VariableNames=["TrueActivity" "PredictedActivity" "Count"]);
writetable(topConfusions, fullfile(resDir, "top_confusions_best_model.csv"));

subjects = unique(subjTest);
subjectAccuracy = arrayfun(@(s) mean(bestPred(subjTest==s)==YTest(subjTest==s)), subjects);
windowCounts = arrayfun(@(s) sum(subjTest==s), subjects);
perSubject = table(subjects(:), windowCounts(:), subjectAccuracy(:), ...
    VariableNames=["Subject" "Windows" "Accuracy"]);
writetable(perSubject, fullfile(resDir, "per_subject_accuracy_best_model.csv"));
if usejava("desktop")
    f = figure("Visible","off", Position=[100 100 2500 1600]); bar(subjects, 100*subjectAccuracy); ylim([0 100]);
    ax = gca; ax.FontSize = 22;
    xlabel("Test subject", FontSize=24); ylabel("Accuracy (%)", FontSize=24); title("Best model: per-subject test accuracy", FontSize=28); grid on;
    exportgraphics(f, fullfile(resDir, "per_subject_accuracy_best_model.png"), Resolution=600); close(f);
end

%% Two misclassified windows beside correctly classified examples of predicted activities
mis = find(offDiag); mis = mis(1:min(2,numel(mis)));
exampleRows = zeros(numel(mis),1); correctRows = zeros(numel(mis),1);
for j = 1:numel(mis)
    exampleRows(j) = mis(j);
    correctRows(j) = find(bestPred == bestPred(mis(j)) & bestPred == YTest, 1, "first");
end
examples = table(exampleRows, subjTest(exampleRows), string(YTest(exampleRows)), string(bestPred(exampleRows)), ...
    correctRows, subjTest(correctRows), string(YTest(correctRows)), ...
    VariableNames=["MisclassifiedRow" "MisclassifiedSubject" "TrueActivity" "PredictedActivity" ...
    "CorrectComparisonRow" "CorrectComparisonSubject" "CorrectComparisonActivity"]);
writetable(examples, fullfile(resDir, "error_examples_phase5.csv"));
if ~usejava("desktop") && ~isempty(mis)
    signalRows = [];
    for j=1:numel(mis)
        ids = [exampleRows(j) correctRows(j)];
        for q=1:2
            X = XTest{ids(q)};
            n = size(X,1);
            signalRows = [signalRows; [repmat(j,n,1) repmat(q,n,1) (1:n)' X]]; %#ok<AGROW>
        end
    end
    signalTable = array2table(signalRows, VariableNames=["Example" "Kind" "Sample" "Signal1" "Signal2" "Signal3" "Signal4" "Signal5" "Signal6" "Signal7" "Signal8" "Signal9"]);
    writetable(signalTable, fullfile(resDir, "error_example_signals_phase5.csv"));
end
if usejava("desktop") && ~isempty(mis)
    f = figure("Visible","off", Position=[100 100 2500 2000]); tl = tiledlayout(numel(mis),2, TileSpacing="compact", Padding="compact");
    for j=1:numel(mis)
        nexttile; plotWindow(XTest{exampleRows(j)}); title("Misclassified: " + string(YTest(exampleRows(j))) + " -> " + string(bestPred(exampleRows(j))));
        nexttile; plotWindow(XTest{correctRows(j)}); title("Correct predicted " + string(bestPred(exampleRows(j))));
    end
    set(findall(f, "-property", "FontSize"), "FontSize", 20);
    title(tl, "Best model error examples: raw 9-channel windows", FontSize=28);
    exportgraphics(f, fullfile(resDir, "error_examples_phase5.png"), Resolution=600); close(f);
end

%% Integrated written interpretation for the report
q1 = sprintf("Table 10 shows test accuracy of H0 %.2f%%, H1 %.2f%%, and H2 %.2f%%. H1 is highest on the test subjects, while validation-subject selection chose %s at %.2f%%; the comparison is interpreted with the per-subject spread from Step 4.", ...
    metrics.TestAccuracy(1), metrics.TestAccuracy(2), metrics.TestAccuracy(3), bestModel, metrics.ValidationSubjectAccuracy(bestIdx));
q2 = sprintf("For %s, the three most frequent confusions are %s -> %s (%d), %s -> %s (%d), and %s -> %s (%d). The largest pair is sitting/standing, which supports the Phase 3 hypothesis: Figure 4 shows that these static postures differ only by a small gravity-direction change. The paired raw-signal examples are in error_examples_phase5.png.", ...
    bestModel, topConfusions.TrueActivity(1), topConfusions.PredictedActivity(1), topConfusions.Count(1), ...
    topConfusions.TrueActivity(2), topConfusions.PredictedActivity(2), topConfusions.Count(2), ...
    topConfusions.TrueActivity(3), topConfusions.PredictedActivity(3), topConfusions.Count(3));
q3 = sprintf("Table 10 shows H0 app CV %.2f%% versus %.2f%% on validation subjects and H1 app CV %.2f%% versus %.2f%%. The Step 5 plot shows the same gap: random window CV mixes 50%%-overlapping windows from the same subjects, whereas subject-held-out validation and test accuracy estimate performance on new people.", ...
    metrics.AppCrossValidationAccuracy(1), metrics.ValidationSubjectAccuracy(1), metrics.AppCrossValidationAccuracy(2), metrics.ValidationSubjectAccuracy(2));
limitations = ["All subjects were young adults, activities were scripted, and the phone was fixed at the waist."; ...
    "The test set has only 9 subjects, so metrics have substantial subject-level uncertainty."; ...
    "The 561 engineered features were designed by the dataset authors with knowledge of the activities."; ...
    "Each model was trained once on one subject split, so run-to-run variability was not estimated."];
lines = ["# Phase 5 Interpretation"; ""; "## Research question 1"; q1; ""; "## Research question 2"; q2; ""; ...
    "## Research question 3"; q3; ""; "## Limitations"; "- " + limitations];
writelines(lines, fullfile(resDir, "phase5_interpretation.md"));
fprintf("Phase 5 complete. Best model by validation-subject accuracy: %s (%.2f%%).\n", bestModel, metrics.ValidationSubjectAccuracy(bestIdx));

function [row, perClass, C] = modelMetrics(name, pred, truth, orderCat, appCV, valAcc)
[C, order] = confusionmat(truth, pred, Order=orderCat);
TP = diag(C); precision = TP ./ sum(C,1)'; recall = TP ./ sum(C,2);
F1 = 2*precision.*recall./(precision+recall);
perClass = table(repmat(string(name),numel(order),1), string(order), precision, recall, F1, ...
    VariableNames=["Model" "Activity" "Precision" "Recall" "F1"]);
row = table(string(name), appCV, valAcc, 100*mean(pred==truth), 100*mean(recall,"omitnan"), 100*mean(F1,"omitnan"), ...
    VariableNames=["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);
end

function x = toNumber(v)
if iscell(v), v=v{1}; end
if isstring(v), x=str2double(v); else, x=double(v); end
end

function plotWindow(X)
plot(X, "LineWidth", 0.5); xlabel("Time sample"); ylabel("Signal"); grid on;
end
