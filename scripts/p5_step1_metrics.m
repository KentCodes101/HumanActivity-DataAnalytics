%[text] # CpE-IPC 311 Final Project - Phase 5, Step 1: Compute the metrics (H0, H1, H2)
%[text] Human Activity Recognition from Smartphone Sensors
%[text] Owner: Role 1 (Project Lead and Integrator). Reviewer: Role 2 (Data Engineer).
%[text] Computes the Table 10 rows and the per-class metrics of all three models from the finalized test predictions of Phase 4. It does not retrain or re-evaluate any model: the test labels are only compared with the saved `yfitH0`, `yfitH1`, and `yfitH2`.
%[text] Review result: the original Step 1 met the handout requirements and its numbers were correct (hand-checked: sum of TP = 2372, 2753, 2648 for H0, H1, H2 out of 2947).
%[text] This revision removes the remaining loopholes:
%[text] - every input file is now required; nothing is skipped because a file is missing
%[text] - a saved model or table that exists must pass its check (no try/catch that skips)
%[text] - a mismatch with `p5_interpret.m` stops the script (it was only flagged before)
%[text] - the claimable-difference rule is now identical to Step 2 (spread of the best model by validation accuracy, plus the "wins on all nine subjects" clause)
%[text] - the final status says FULLY VERIFIED only if no check was skipped, and every unverified item is listed and copied into the disclosures file \
%[text] Reads:  `results/phase2_data.mat`, `split.mat`, `h0_tables.mat`, `h1_tables.mat`, `modelH0.mat`, `yfitH0/H1/H2.mat`, `netH2.mat`, `settings_log_H0/H1/H2.csv`, `metrics_phase5.csv`; optional: `modelH1.mat` (without it the H1 validation re-check is reported as unverified)
%[text] Writes: `metrics_H0/H1/H2.csv` (fractions), `per_class_metrics_H0/H1/H2.csv`, `confusion_phase5_H0/H1/H2.csv`, `p5_step1_H0/H1/H2.mat`, `table10_step1.csv` (percent), `per_subject_spread_step1.csv`, `p5_step1_provenance.csv`, `p5_step1_disclosures.txt`, `p5_step1_audit.csv`
rng(311);                                   % persistent rule: repeatable randomness
audit = table(strings(0,1), strings(0,1), VariableNames=["Check" "Result"]);
%%
%[text] ## 1. Locate the project and check that every input exists
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try % the Live Editor can run a temporary copy of the script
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
else
    root = here;
end
resDir = fullfile(root, "results");

required = ["phase2_data.mat" "split.mat" "h0_tables.mat" "h1_tables.mat" "modelH0.mat" ...
    "yfitH0.mat" "yfitH1.mat" "yfitH2.mat" "netH2.mat" ...
    "settings_log_H0.csv" "settings_log_H1.csv" "settings_log_H2.csv" "metrics_phase5.csv"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));
%%
%[text] ## 2. Load the labels and the saved predictions, and check them
%[text] The test set is the provider's official test folder: 2,947 windows from 9 subjects. Each prediction vector must be categorical, defined, one entry per test window, and use exactly the class order of the training labels (verified explicitly below).
P = load(fullfile(resDir, "phase2_data.mat"), "XVal", "YVal", "YTrain", "YTest", "XTest", "subjTest");
YTest = P.YTest(:); YVal = P.YVal(:); subjTest = P.subjTest(:);
classNames = categories(P.YTrain);
nTest = numel(YTest);
expectedNames = ["walking" "walking upstairs" "walking downstairs" "sitting" "standing" "laying"]';
expectedCounts = [496 471 420 491 532 537]'; % Phase 1 output, official test folder

audit = addCheck(audit, "Class names and order are the six activities of the handout", isequal(string(classNames), expectedNames));
audit = addCheck(audit, "YTest and YVal use the same class order as YTrain", ...
    isequal(categories(YTest), classNames) && isequal(categories(YVal), classNames));
audit = addCheck(audit, "Test set has 2,947 windows from 9 subjects", nTest == 2947 && numel(subjTest) == nTest && numel(unique(subjTest)) == 9);
audit = addCheck(audit, "Test windows per activity match the Phase 1 counts", isequal(countcats(YTest), expectedCounts));
audit = addCheck(audit, "Validation set has 1,362 windows", numel(YVal) == 1362);
audit = addCheck(audit, "XTest and XVal are cell arrays of 128-by-9 sequences", ...
    iscell(P.XTest) && numel(P.XTest) == nTest && isequal(size(P.XTest{1}), [128 9]) && ...
    iscell(P.XVal) && numel(P.XVal) == numel(YVal) && isequal(size(P.XVal{1}), [128 9]));

% The subject split must match split.mat and be disjoint (split.mat is required)
S = load(fullfile(resDir, "split.mat"), "trainSubjects", "valSubjects", "testSubjects");
audit = addCheck(audit, "Test subjects in phase2_data.mat match split.mat", isequal(unique(subjTest), sort(S.testSubjects(:))));
audit = addCheck(audit, "Train, validation, and test subjects do not overlap (17 / 4 / 9)", ...
    isempty(intersect(S.trainSubjects, S.valSubjects)) && ...
    isempty(intersect(S.trainSubjects, subjTest)) && ...
    isempty(intersect(S.valSubjects, subjTest)) && ...
    numel(S.trainSubjects) == 17 && numel(S.valSubjects) == 4 && numel(S.testSubjects) == 9);

H0t = load(fullfile(resDir, "h0_tables.mat"), "T0test", "T0val");
T0test = H0t.T0test; T0val = H0t.T0val;
T1 = load(fullfile(resDir, "h1_tables.mat"), "T1test", "T1val");
T1test = T1.T1test; T1val = T1.T1val;
audit = addCheck(audit, "H0 test table has 18 statistics + Activity, in the same window order as YTest", ...
    width(T0test) == 19 && isequal(string(T0test.Activity(:)), string(YTest)));
audit = addCheck(audit, "H0 validation table is in the same window order as YVal", ...
    height(T0val) == numel(YVal) && isequal(string(T0val.Activity(:)), string(YVal)));
audit = addCheck(audit, "H1 test table has 561 features + Activity, in the same window order as YTest", ...
    width(T1test) == 562 && isequal(string(T1test.Activity(:)), string(YTest)));
audit = addCheck(audit, "H1 validation table is in the same window order as YVal", ...
    height(T1val) == numel(YVal) && isequal(string(T1val.Activity(:)), string(YVal)));

% Load the predictions (loadPrediction asserts type, length, completeness, class order)
yfitH0 = loadPrediction(resDir, "yfitH0");
yfitH1 = loadPrediction(resDir, "yfitH1");
yfitH2 = loadPrediction(resDir, "yfitH2");
% FIX 1: explicit, real checks (previously a constant true)
predList = {yfitH0, yfitH1, yfitH2};
predNames = ["yfitH0" "yfitH1" "yfitH2"];
for k = 1:3
    y = predList{k};
    audit = addCheck(audit, predNames(k) + " is categorical, fully defined, has 2,947 entries", ...
        iscategorical(y) && ~any(isundefined(y)) && numel(y) == nTest);
    audit = addCheck(audit, predNames(k) + " uses exactly the training class order", isequal(categories(y), classNames));
end
fprintf("Test windows: %d | classes: %d\n", nTest, numel(classNames));
%%
%[text] ## 3. Provenance: prove the test predictions were not changed after the first run
%[text] The first run stores a SHA-256 fingerprint of each yfit file. Every later run compares against it, so any later overwrite (a second use of the test set) is detected. This replaces the file-timestamp table, whose entries were all identical.
provFile = fullfile(resDir, "p5_step1_provenance.csv");
fileList = ["yfitH0.mat" "yfitH1.mat" "yfitH2.mat" "netH2.mat"]';
hashNow = arrayfun(@(f) fileSha256(fullfile(resDir, f)), fileList);
if isfile(provFile)
    Pv = readtable(provFile, TextType="string");
    okProv = isequal(string(Pv.File), fileList) && isequal(string(Pv.SHA256), hashNow);
    audit = addCheck(audit, "yfit and netH2 files are unchanged since the first Step 1 run (SHA-256)", okProv);
else
    Pv = table(fileList, hashNow, repmat(string(datetime("now", Format="yyyy-MM-dd HH:mm:ss")), numel(fileList), 1), ...
        VariableNames=["File" "SHA256" "FirstRecorded"]);
    writetable(Pv, provFile);
    audit = addSkip(audit, "yfit and netH2 files unchanged since first run", "first run: fingerprints recorded in p5_step1_provenance.csv");
end
disp(Pv);
%%
%[text] ## 4. Read the model-selection information from the settings logs
%[text] The H0 and H1 logs store accuracies as percentages and the H2 log stores fractions; both units are checked. The code proves that the selected H0 and H1 models have the highest validation-subject accuracy (selection never used the test set).
L0 = readtable(fullfile(resDir, "settings_log_H0.csv"), TextType="string");
L1 = readtable(fullfile(resDir, "settings_log_H1.csv"), TextType="string");
L2 = readtable(fullfile(resDir, "settings_log_H2.csv"));
needed = ["AppCVAccuracy" "ValSubjectAccuracy"];
audit = addCheck(audit, "H0 and H1 logs have AppCVAccuracy and ValSubjectAccuracy columns", ...
    all(ismember(needed, string(L0.Properties.VariableNames))) && all(ismember(needed, string(L1.Properties.VariableNames))));
audit = addCheck(audit, "H0 and H1 logs store percentages (0 to 100), not fractions", ...
    max(L0.ValSubjectAccuracy) > 1.5 && max(L1.ValSubjectAccuracy) > 1.5 && ...
    max(L0.AppCVAccuracy) <= 100 && max(L1.AppCVAccuracy) <= 100 && ...
    min([L0.ValSubjectAccuracy; L1.ValSubjectAccuracy]) >= 0);
audit = addCheck(audit, "H2 log has ValidationSubjectAccuracy as a fraction (0 to 1)", ...
    ismember("ValidationSubjectAccuracy", string(L2.Properties.VariableNames)) && height(L2) >= 1 && ...
    all(L2.ValidationSubjectAccuracy >= 0 & L2.ValidationSubjectAccuracy <= 1));

sel0 = L0(L0.Selected == 1, :);
audit = addCheck(audit, "H0 log has exactly one selected model", height(sel0) == 1);
audit = addCheck(audit, "Selected H0 model has the highest validation-subject accuracy", ...
    sel0.ValSubjectAccuracy >= max(L0.ValSubjectAccuracy) - 1e-9);

[~, i1] = max(L1.ValSubjectAccuracy);
sel1 = L1(i1, :);
if ismember("Selected", string(L1.Properties.VariableNames))
    flagged = L1(L1.Selected == 1, :);
    audit = addCheck(audit, "The H1 row flagged as selected has the highest validation-subject accuracy", ...
        height(flagged) == 1 && flagged.ValSubjectAccuracy >= max(L1.ValSubjectAccuracy) - 1e-9);
end

% H1 must record the PCA setting (95% explained variance) in its log
varNames = string(L1.Properties.VariableNames);
pcaCols = varNames(contains(varNames, "PCA", IgnoreCase=true));
rowText = strings(1, 0);
for v = varNames
    if isstring(L1.(v)) || iscellstr(L1.(v)) %#ok<ISCLSTR>
        rowText(end+1) = string(L1.(v)(i1)); %#ok<SAGROW>
    end
end
audit = addCheck(audit, "H1 log records the PCA 95% setting for the selected model", ...
    ~isempty(pcaCols) || any(contains(rowText, "PCA", IgnoreCase=true) & contains(rowText, "95")));

fprintf("\nSelected H0 model (%d candidates in the log):\n", height(L0));
printRow(sel0);
fprintf("\nSelected H1 model (%d candidates in the log):\n", height(L1));
printRow(sel1);

% Recompute the H0 validation-subject accuracy from the saved H0 model (validation windows only).
% modelH0.mat is required, and any error in this block stops the script.
M0 = load(fullfile(resDir, "modelH0.mat"), "trainedModel", "predictorNames");
yv0 = predict(M0.trainedModel, T0val(:, M0.predictorNames));
accV0 = 100 * mean(string(yv0(:)) == string(T0val.Activity(:)));
audit = addCheck(audit, "Recomputed H0 validation accuracy (saved model, validation windows) matches the log", ...
    abs(accV0 - sel0.ValSubjectAccuracy) < 1e-6);

% H1: re-check the validation accuracy when a saved H1 model exists. If the file exists the
% check must pass (no try/catch). If it does not exist, the item is listed as UNVERIFIED in
% the final status and in the disclosures. To enable: export the winner from Classification
% Learner as trainedModel, then run  save(fullfile(resDir,"modelH1.mat"),"trainedModel")
% This uses validation windows only and never the test set.
h1File = fullfile(resDir, "modelH1.mat");
if isfile(h1File)
    M1 = load(h1File, "trainedModel");
    yv1 = M1.trainedModel.predictFcn(T1val);
    accV1 = 100 * mean(string(yv1(:)) == string(T1val.Activity(:)));
    audit = addCheck(audit, "Recomputed H1 validation accuracy (saved model) matches the log", abs(accV1 - sel1.ValSubjectAccuracy) < 1e-3);
else
    audit = addSkip(audit, "Recomputed H1 validation accuracy matches the log", ...
        "modelH1.mat not found; the H1 validation accuracy is taken from the log only");
end
%%
%[text] ## 5. Validation-subject accuracy of H2
%[text] H2 has no app cross-validation (trained with trainnet), so that column is NaN. Its validation-subject accuracy is recomputed from the saved network on the validation subjects only; the test set is not touched.
saved = load(fullfile(resDir, "netH2.mat"), "net", "classNames");
net = saved.net;
audit = addCheck(audit, "netH2.mat uses the same class order as the training labels", isequal(saved.classNames, classNames));
XVal = P.XVal;
transposeSeq = false;
try
    minibatchpredict(net, XVal(1:2));
catch firstErr
    try
        minibatchpredict(net, cellfun(@transpose, XVal(1:2), UniformOutput=false));
        transposeSeq = true;
    catch
        rethrow(firstErr);
    end
end
if transposeSeq
    XValIn = cellfun(@transpose, XVal, UniformOutput=false);
else
    XValIn = XVal;
end
yVal = scores2label(minibatchpredict(net, XValIn), classNames);
valAccH2 = mean(yVal(:) == YVal);
fprintf("H2 validation-subject accuracy: %.2f%%\n", 100*valAccH2);
audit = addCheck(audit, "H2 validation accuracy from the saved network matches the last row of settings_log_H2.csv", ...
    abs(L2.ValidationSubjectAccuracy(end) - valAccH2) <= 1e-3);
%%
%[text] ## 6. Confusion matrices and per-class metrics
%[text] With C = `confusionmat`(YTest, yfit), rows are true activities and columns are predicted. TP is the diagonal, FP is the column sum minus TP, FN is the row sum minus TP. A class that is never predicted gets precision 0, and a class with precision + recall = 0 gets F1 = 0; this cleanup runs before the macro averages. FIX 2: every model is ALSO recomputed by independent logical counting (no `confusionmat`).
codes = ["H0" "H1" "H2"];
names = ["H0: simple statistics" "H1: engineered features" "H2: LSTM"];
preds = {yfitH0, yfitH1, yfitH2};
appCV = [sel0.AppCVAccuracy/100, sel1.AppCVAccuracy/100, NaN]; % fractions
valAcc = [sel0.ValSubjectAccuracy/100, sel1.ValSubjectAccuracy/100, valAccH2];

R = cell(1, 3);
for k = 1:3
    R{k} = classMetrics(YTest, preds{k}, classNames);
    audit = addCheck(audit, names(k) + ": confusion matrix counts all 2,947 windows with the true class sizes", ...
        sum(R{k}.C, "all") == nTest && isequal(sum(R{k}.C, 2), expectedCounts));
    audit = addCheck(audit, names(k) + ": total FP equals total FN", sum(R{k}.perClass.FP) == sum(R{k}.perClass.FN));
    m4 = [R{k}.testAccuracy R{k}.macroPrecision R{k}.macroRecall R{k}.macroF1];
    audit = addCheck(audit, names(k) + ": all metrics are finite numbers between 0 and 1", all(isfinite(m4)) && all(m4 >= 0 & m4 <= 1));

    % Independent recomputation by logical counting
    ind = independentMetrics(YTest, preds{k}, classNames);
    d = max(abs([ind.TP - R{k}.perClass.TP; ind.FP - R{k}.perClass.FP; ind.FN - R{k}.perClass.FN]));
    dm = max(abs([ind.precision - R{k}.perClass.Precision; ind.recall - R{k}.perClass.Recall; ind.f1 - R{k}.perClass.F1]));
    audit = addCheck(audit, names(k) + ": independent logical-counting recomputation matches confusionmat results", d == 0 && dm < 1e-12);

    fprintf("\n%s\n", names(k));
    disp(R{k}.perClass);
    fprintf("Test accuracy %.2f%% | macro precision %.2f%% | macro recall %.2f%% | macro F1 %.2f%%\n", ...
        100*R{k}.testAccuracy, 100*R{k}.macroPrecision, 100*R{k}.macroRecall, 100*R{k}.macroF1);
end
%%
%[text] ## 7. Table 10 (all models, percent)
%[text] One line per model so nothing is cut off in the PDF. The per-model CSV files keep fractions (0 to 1); `table10_step1.csv` uses percent for every column.
Table10 = table(names', 100*appCV', 100*valAcc', ...
    100*cellfun(@(r) r.testAccuracy, R)', 100*cellfun(@(r) r.macroPrecision, R)', ...
    100*cellfun(@(r) r.macroRecall, R)', 100*cellfun(@(r) r.macroF1, R)', ...
    VariableNames=["Model" "AppCV_pct" "ValSubject_pct" "Test_pct" "MacroPrecision_pct" "MacroRecall_pct" "MacroF1_pct"]);
audit = addCheck(audit, "Table 10 is complete: only the H2 app cross-validation entry is empty", ...
    all(isfinite(Table10{:, 3:end}), "all") && all(isfinite(Table10.AppCV_pct(1:2))) && isnan(Table10.AppCV_pct(3)));
writetable(Table10, fullfile(resDir, "table10_step1.csv"));
fprintf("%-26s %9s %9s %9s %9s %9s %9s\n", "Model", "AppCV", "ValSubj", "Test", "MacroPrec", "MacroRec", "MacroF1");
for k = 1:3
    if isnan(Table10.AppCV_pct(k)), appStr = "n/a"; else, appStr = sprintf("%.2f", Table10.AppCV_pct(k)); end
    fprintf("%-26s %9s %9.2f %9.2f %9.2f %9.2f %9.2f\n", names(k), appStr, Table10.ValSubject_pct(k), ...
        Table10.Test_pct(k), Table10.MacroPrecision_pct(k), Table10.MacroRecall_pct(k), Table10.MacroF1_pct(k));
end
%%
%[text] ## 8. Save the handoff files and read them back
%[text] File names and fraction units match the earlier per-model scripts, so Steps 2 to 5 and `p5_interpret.m` keep working. Every CSV is read back and compared with memory.
for k = 1:3
    metricsRow = table(names(k), appCV(k), valAcc(k), R{k}.testAccuracy, R{k}.macroRecall, R{k}.macroF1, ...
        VariableNames=["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);
    perClass = R{k}.perClass; C = R{k}.C; testAccuracy = R{k}.testAccuracy;
    macroRecall = R{k}.macroRecall; macroF1 = R{k}.macroF1; macroPrecision = R{k}.macroPrecision;
    writetable(metricsRow, fullfile(resDir, "metrics_" + codes(k) + ".csv"));
    writetable(perClass, fullfile(resDir, "per_class_metrics_" + codes(k) + ".csv"));
    writematrix(C, fullfile(resDir, "confusion_phase5_" + codes(k) + ".csv"));
    save(fullfile(resDir, "p5_step1_" + codes(k) + ".mat"), "metricsRow", "perClass", "C", ...
        "classNames", "testAccuracy", "macroPrecision", "macroRecall", "macroF1");

    back = readtable(fullfile(resDir, "metrics_" + codes(k) + ".csv"), TextType="string");
    backPC = readtable(fullfile(resDir, "per_class_metrics_" + codes(k) + ".csv"), TextType="string");
    backC = readmatrix(fullfile(resDir, "confusion_phase5_" + codes(k) + ".csv"));
    wrote = [back.ValidationSubjectAccuracy back.TestAccuracy back.MacroRecall back.MacroF1];
    kept = [valAcc(k) R{k}.testAccuracy R{k}.macroRecall R{k}.macroF1];
    appOK = (isnan(appCV(k)) && isnan(back.AppCrossValidationAccuracy)) || abs(back.AppCrossValidationAccuracy - appCV(k)) < 1e-9;
    audit = addCheck(audit, names(k) + ": saved CSV files read back equal the values in memory", ...
        max(abs(wrote - kept)) < 1e-9 && appOK && isequal(backC, C) && ...
        max(abs(backPC.F1 - perClass.F1)) < 1e-9 && isequal(string(backPC.Activity), perClass.Activity));
end
fprintf("Saved metrics, per-class metrics, confusion matrices, and .mat handoffs for H0, H1, and H2.\n");
fprintf("Saved table10_step1.csv. Send the metrics files to the Project Lead (Role 1).\n");
%%
%[text] ## 9. Cross-check against `p5_interpret.m`
%[text] NOTE: `p5_interpret.m` is also your own code, so agreement shows consistency between two scripts, not independence from your data. The truly independent check is Section 6.
M = readtable(fullfile(resDir, "metrics_phase5.csv"), TextType="string");
maxDiff = zeros(3, 1); status = strings(3, 1);
for k = 1:3
    row = M(startsWith(M.Model, codes(k)), :);
    assert(height(row) == 1, "metrics_phase5.csv has a missing or duplicated row for %s.", codes(k));
    mine = [100*valAcc(k) 100*R{k}.testAccuracy 100*R{k}.macroRecall 100*R{k}.macroF1];
    theirs = [row.ValidationSubjectAccuracy row.TestAccuracy row.MacroRecall row.MacroF1];
    maxDiff(k) = max(abs(mine - theirs));
    if maxDiff(k) < 1e-6, status(k) = "match"; else, status(k) = "MISMATCH"; end
end
disp(table(codes', maxDiff, status, VariableNames=["Model" "MaxAbsDiff_pct_points" "Status"]));
% A mismatch stops the script: rerun p5_interpret.m, then this script.
audit = addCheck(audit, "Results agree with p5_interpret.m (metrics_phase5.csv)", all(status == "match"));
%%
%[text] ## 10. Weakest classes and most common confusion (notes for the discussion)
%[text] Evidence for the Phase 3 hypotheses and for research question 2.
for k = 1:3
    C = R{k}.C;
    E = C - diag(diag(C));
    [nWrong, idx] = max(E, [], "all", "linear");
    [i, j] = ind2sub(size(E), idx);
    [~, worst] = sort(R{k}.perClass.F1);
    fprintf("%s\n", names(k));
    fprintf("  Most common confusion: %s predicted as %s (%d windows)\n", classNames{i}, classNames{j}, nWrong);
    fprintf("  Lowest F1: %s (%.3f), then %s (%.3f)\n", ...
        string(R{k}.perClass.Activity(worst(1))), R{k}.perClass.F1(worst(1)), ...
        string(R{k}.perClass.Activity(worst(2))), R{k}.perClass.F1(worst(2)));
end
%%
%[text] ## 11. Per-subject spread and whether differences are claimable (same rule as Step 2)
%[text] The handout forbids calling one model better when the test-accuracy difference is smaller than the per-subject spread of the best model, unless the advantage is consistent on every subject. This section applies exactly the rule of `p5_step2_model_comparison.m`: the best model is the one with the highest validation-subject accuracy (as in Step 3), its spread is the range of its nine per-subject accuracies, and a pair is decided by the size of the difference or by who wins on all nine subjects. Step 2 remains the authoritative result.
subjList = unique(subjTest);
subjAcc = zeros(numel(subjList), 3);
for k = 1:3
    subjAcc(:, k) = arrayfun(@(s) 100*mean(preds{k}(subjTest == s) == YTest(subjTest == s)), subjList);
end
disp(array2table([subjList subjAcc], VariableNames=["Subject" codes]));
spread = table(codes', min(subjAcc)', max(subjAcc)', (max(subjAcc) - min(subjAcc))', std(subjAcc)', ...
    VariableNames=["Model" "MinSubjectAcc" "MaxSubjectAcc" "Range" "StdDev"]);
disp(spread);
writetable(spread, fullfile(resDir, "per_subject_spread_step1.csv"));
audit = addCheck(audit, "Per-subject accuracies are consistent with overall test accuracy (window-weighted)", ...
    all(abs(arrayfun(@(k) sum(arrayfun(@(s) sum(preds{k}(subjTest == s) == YTest(subjTest == s)), subjList)) / nTest * 100, 1:3) ...
    - Table10.Test_pct') < 1e-9));
audit = addCheck(audit, "The 9 test subjects together contain all 2,947 test windows", ...
    sum(arrayfun(@(s) sum(subjTest == s), subjList)) == nTest && numel(subjList) == 9);

[~, bestIdx] = max(valAcc);                 % best model by validation-subject accuracy
spreadRange = spread.Range(bestIdx);
fprintf("Best model by validation-subject accuracy: %s | its per-subject range: %.2f points\n", codes(bestIdx), spreadRange);

pairs = [1 2; 1 3; 2 3];
pairRows = strings(3, 1); pairDiff = zeros(3, 1); pairWins = strings(3, 1); pairVerdict = strings(3, 1);
for p = 1:3
    a = pairs(p, 1); b = pairs(p, 2);
    d = Table10.Test_pct(b) - Table10.Test_pct(a);
    winsA = sum(subjAcc(:, a) > subjAcc(:, b));
    winsB = sum(subjAcc(:, b) > subjAcc(:, a));
    ties = numel(subjList) - winsA - winsB;
    pairRows(p) = codes(a) + " vs " + codes(b);
    pairDiff(p) = abs(d);
    pairWins(p) = sprintf("%s=%d, %s=%d, ties=%d", codes(a), winsA, codes(b), winsB, ties);
    leader = codes(a);
    if d > 0, leader = codes(b); end
    if abs(d) >= spreadRange
        pairVerdict(p) = leader + ": difference larger than the per-subject range (claim allowed)";
    elseif winsA == numel(subjList)
        pairVerdict(p) = codes(a) + ": wins on all nine subjects (claim allowed)";
    elseif winsB == numel(subjList)
        pairVerdict(p) = codes(b) + ": wins on all nine subjects (claim allowed)";
    else
        pairVerdict(p) = "do NOT claim a winner (difference smaller than the range, not consistent across subjects)";
    end
end
disp(table(pairRows, pairDiff, pairWins, pairVerdict, VariableNames=["Pair" "TestAccDiff_pct_points" "SubjectWins" "Verdict"]));
% Validation vs test ranking (4 validation subjects is a noisy selector)
[~, rankVal] = sort(Table10.ValSubject_pct, "descend");
[~, rankTest] = sort(Table10.Test_pct, "descend");
fprintf("Ranking by validation-subject accuracy: %s\n", strjoin(codes(rankVal), " > "));
fprintf("Ranking by test accuracy:               %s\n", strjoin(codes(rankTest), " > "));
if ~isequal(rankVal, rankTest)
    fprintf("The rankings differ: with only 4 validation subjects the validation score is noisy. Mention this in RQ1.\n");
end
%%
%[text] ## 12. Disclosures to state in the report
%[text] These are facts about the workflow that a reviewer or the instructor could question.
disclosures = [ ...
    "H0 app cross-validation (96.61%): computed by a 5-fold cvpartition loop in p4a_H0.m, not read from the Classification Learner app. It uses the same 5-fold random-window design the app uses."
    "H0 training: models were fitted with fitcensemble/fitcecoc/fitcknn/fitcnet in code instead of the Classification Learner app; scripts/predictH0.m is the reusable predictor. State this and that the selection rule (highest validation-subject accuracy) was unchanged."
    "H1 app cross-validation values were transcribed from the Classification Learner model list into p4b_H1.m; re-verify them against the app before submission."
    "Phase 2 Model Analysis: a linear-SVM stand-in was evaluated on the official test set (test accuracy 95.55%) as a pipeline demonstration. It was never used to select any model or setting. Prefer to delete that test evaluation from p2_scrub.m, or label it clearly as a discarded stand-in."
    "H2 has no app cross-validation (trained with trainnet), so its entry in Table 10 is n/a."
    "File timestamps of the Phase 4 outputs are identical, so they do not prove the order of events; the SHA-256 fingerprints in results/p5_step1_provenance.csv and the Git commit history are the evidence that the test predictions were produced once."
    "Each model was trained once on one split; no run-to-run variability estimate exists. The test set has 9 subjects."];
% Items that this run could not verify are added automatically (never hidden)
unverified = audit.Check(startsWith(audit.Result, "skipped"));
unverifiedReason = audit.Result(startsWith(audit.Result, "skipped"));
for q = 1:numel(unverified)
    disclosures(end+1, 1) = "UNVERIFIED in this run: " + unverified(q) + " (" + extractAfter(unverifiedReason(q), "skipped: ") + ")."; %#ok<SAGROW>
end
writelines(disclosures, fullfile(resDir, "p5_step1_disclosures.txt"));
fprintf("\nDisclosures saved to results/p5_step1_disclosures.txt:\n");
fprintf(" - %s\n", disclosures);
%%
%[text] ## 13. Audit summary
%[text] "pass" means the check ran and held. A failed check stops the script before this point. "skipped" means the evidence was not available; it is listed below and is never counted as a pass. The script says FULLY VERIFIED only when nothing was skipped.
disp(audit);
writetable(audit, fullfile(resDir, "p5_step1_audit.csv"));
nPass = sum(audit.Result == "pass");
nSkip = sum(startsWith(audit.Result, "skipped"));
assert(nPass + nSkip == height(audit), "Audit contains a row that is neither pass nor skipped.");
fprintf("%d of %d checks passed, %d skipped (unverified).\n", nPass, height(audit), nSkip);
if nSkip == 0
    disp("STEP 1 FULLY VERIFIED: every check passed.");
else
    disp("STEP 1 PARTLY VERIFIED: these items could not be verified in this run:");
    fprintf(" - %s\n", audit.Check(startsWith(audit.Result, "skipped")));
end
%%
%[text] ## Local functions (must stay at the end of the script)
function audit = addCheck(audit, description, condition)
    % Stops the script if a check fails; otherwise records it as a pass
    condition = all(condition(:));
    assert(condition, "Check failed: %s", description);
    audit = [audit; table(string(description), "pass", VariableNames=["Check" "Result"])];
end

function audit = addSkip(audit, description, reason)
    % Records a check that could not run, so it is never silently dropped
    audit = [audit; table(string(description), "skipped: " + string(reason), VariableNames=["Check" "Result"])];
end

function y = loadPrediction(resDir, varName)
    % Loads a saved prediction vector as a column; validity is checked in the main script
    S = load(fullfile(resDir, varName + ".mat"), varName);
    y = S.(varName);
    assert(iscategorical(y), "%s must be categorical.", varName);
    y = y(:);
end

function h = fileSha256(f)
    % SHA-256 fingerprint of a file (uses the Java runtime bundled with MATLAB)
    fid = fopen(f, "r");
    bytes = fread(fid, Inf, "*uint8");
    fclose(fid);
    md = java.security.MessageDigest.getInstance("SHA-256");
    md.update(typecast(bytes, "int8"));
    d = typecast(md.digest, "uint8");
    h = lower(string(reshape(dec2hex(d)', 1, [])));
end

function printRow(row)
    % Prints every column of a one-row settings-log table, one per line
    for v = string(row.Properties.VariableNames)
        x = row.(v);
        if iscell(x), x = x{1}; end
        fprintf("  %-22s %s\n", v, string(x));
    end
end

function out = classMetrics(yTrue, yPred, classNames)
    [C, order] = confusionmat(yTrue, yPred, Order=classNames);
    TP = diag(C);
    FP = sum(C, 1)' - TP;
    FN = sum(C, 2) - TP;
    precision = TP ./ (TP + FP); % equation (2)
    recall = TP ./ (TP + FN);    % equation (3)
    precision(isnan(precision)) = 0; % clean NaN first ...
    recall(isnan(recall)) = 0;
    f1 = 2 * precision .* recall ./ (precision + recall); % equation (4)
    f1(isnan(f1)) = 0; % ... so no class leaves NaN in the macro F1
    out.C = C;
    out.perClass = table(string(order), TP, FP, FN, precision, recall, f1, ...
        VariableNames=["Activity" "TP" "FP" "FN" "Precision" "Recall" "F1"]);
    out.testAccuracy = sum(TP) / sum(C, "all");
    assert(abs(out.testAccuracy - mean(yPred == yTrue)) < 1e-12, "Accuracy from the matrix disagrees with the direct count.");
    out.macroPrecision = mean(precision);
    out.macroRecall = mean(recall);
    out.macroF1 = mean(f1);
end

function out = independentMetrics(yTrue, yPred, classNames)
    % Second method: logical counting per class, no confusionmat
    n = numel(classNames);
    TP = zeros(n, 1); FP = zeros(n, 1); FN = zeros(n, 1);
    for c = 1:n
        isTrue = yTrue == classNames{c};
        isPred = yPred == classNames{c};
        TP(c) = sum(isTrue & isPred);
        FP(c) = sum(~isTrue & isPred);
        FN(c) = sum(isTrue & ~isPred);
    end
    precision = TP ./ max(TP + FP, 1); % 0 when a class is never predicted
    recall = TP ./ max(TP + FN, 1);
    denom = precision + recall;
    f1 = zeros(n, 1);
    f1(denom > 0) = 2 * precision(denom > 0) .* recall(denom > 0) ./ denom(denom > 0);
    out = struct("TP", TP, "FP", FP, "FN", FN, "precision", precision, "recall", recall, "f1", f1);
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
