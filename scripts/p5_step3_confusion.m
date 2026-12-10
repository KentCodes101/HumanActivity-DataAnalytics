%[text] # CpE-IPC 311 Final Project - Phase 5, Step 3: Analyze the Confusions
%[text] Human Activity Recognition from Smartphone Sensors
%[text] Owner: Role 2 (Data Engineer). Reviewer: Role 4 (Classical ML Modeler).
%[text] This step draws `confusionchart(YTest, yfit)` for each of the three models, lists the three most frequent confusions (true activity, predicted activity, count) of the best model, and compares them with the two hypotheses written in Phase 3.
%[text] Inputs (nothing is retrained and no model is run on the test set here):
%[text] - `results/phase2_data.mat` (YTest, from Phase 2)
%[text] - `results/yfitH0.mat`, `results/yfitH1.mat`, `results/yfitH2.mat` (saved test-set predictions, from Phase 4)
%[text] - `results/settings_log_H0.csv`, `results/settings_log_H1.csv`, `results/metrics_H2.csv` (validation-subject accuracies, used only to name the best model) \
%[text] Outputs: three confusion charts (`results/p5_step3_confusion_H0.png`, `_H1.png`, `_H2.png`), `results/p5_step3_top_confusions.csv`, `results/p5_step3_hypotheses.csv`, and `results/p5_step3_confusion.mat` for the Project Lead.
rng(311);                                   % persistent rule: repeatable randomness
%%
%[text] ## 1. Locate the project and check that every input exists
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try   % the Live Editor can run a temporary copy of the script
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

required = ["phase2_data.mat" "yfitH0.mat" "yfitH1.mat" "yfitH2.mat" ...
            "settings_log_H0.csv" "settings_log_H1.csv" "metrics_H2.csv"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));
%%
%[text] ## 2. Load the true test labels and the three prediction vectors
%[text] Every prediction vector is converted to the class order of `YTest`, so the rows and columns of all three confusion matrices refer to the same activities in the same order. A check stops the script if any prediction has an unknown activity name or the wrong length.
P = load(fullfile(resDir, "phase2_data.mat"), "YTest");
YTest = P.YTest(:);
classNames = categories(YTest);             % walking, walking upstairs, ..., laying
assert(numel(classNames) == 6 && ~any(isundefined(YTest)), "YTest must hold six defined activities.");

codes  = ["H0" "H1" "H2"];
labels = ["H0: simple statistics" "H1: engineered features" "H2: LSTM"];
yfit = cell(1, 3);
for k = 1:3
    varName = "yfit" + codes(k);
    S = load(fullfile(resDir, varName + ".mat"), varName);
    yfit{k} = alignLabels(S.(varName), classNames, varName);
    assert(numel(yfit{k}) == numel(YTest), "%s has %d predictions; YTest has %d windows.", ...
           varName, numel(yfit{k}), numel(YTest));
end
fprintf("Test windows: %d | classes: %s\n", numel(YTest), strjoin(string(classNames), ", "));
%%
%[text] ## 3. Confusion charts for all three models
%[text] Each chart is drawn with `confusionchart(YTest, yfit)`. Rows are the true activities and columns the predicted activities, so every off-diagonal cell counts one kind of error. The row summary shows recall per activity and the column summary shows precision per activity.
C = cell(1, 3);
testAcc = zeros(3, 1);
for k = 1:3
    f = figure(Name="Confusion " + codes(k), Position=[100 100 820 620]);
    cm = confusionchart(YTest, yfit{k});
    cm.Title = labels(k) + " - test subjects (" + numel(YTest) + " windows)";
    cm.RowSummary = "row-normalized";
    cm.ColumnSummary = "column-normalized";
    exportgraphics(f, fullfile(resDir, "p5_step3_confusion_" + codes(k) + ".png"), Resolution=200);

    % Same counts as a matrix, in the fixed class order, for the analysis below
    C{k} = confusionmat(YTest, yfit{k}, Order=classNames);
    assert(sum(C{k}, "all") == numel(YTest), "%s: the matrix does not count every window.", codes(k));
    [~, ord] = ismember(classNames, string(cm.ClassLabels));   % chart and matrix must agree
    assert(isequal(double(cm.NormalizedValues(ord, ord)), C{k}), "%s: chart and matrix disagree.", codes(k));
    writetable(array2table(C{k}, VariableNames=string(classNames)', RowNames=string(classNames)), ...
               fullfile(resDir, "p5_step3_confusion_" + codes(k) + ".csv"), WriteRowNames=true);
    testAcc(k) = 100 * trace(C{k}) / numel(YTest);
end
%[text] **Figures (confusion charts).** Test-set confusion matrices of H0, H1, and H2 on the 9 test subjects. Rows are true activities and columns predicted activities; the diagonal holds the correctly classified windows.
%%
%[text] ## 4. Identify the best model
%[text] The best model is the one with the highest **validation-subject accuracy** (the selection measure of Section 9.1), the same rule used in the integrated `p5_interpret.m`. The test set is not used to choose it. Test accuracy and macro F1 are shown beside it only for reference.
L0 = readtable(fullfile(resDir, "settings_log_H0.csv"), TextType="string");
L1 = readtable(fullfile(resDir, "settings_log_H1.csv"), TextType="string");
L2 = readtable(fullfile(resDir, "metrics_H2.csv"),      TextType="string");

sel = L0.Selected;
if ~islogical(sel), sel = ismember(lower(string(sel)), ["true" "1"]); end
if nnz(sel) ~= 1, [~, i0] = max(L0.ValSubjectAccuracy); else, i0 = find(sel); end
valAcc = [toPercent(L0.ValSubjectAccuracy(i0))
          toPercent(max(L1.ValSubjectAccuracy))
          toPercent(L2.ValidationSubjectAccuracy(1))];
macroF1 = cellfun(@macroF1Percent, C)';

summaryTable = table(labels', valAcc, testAcc, macroF1, ...
    VariableNames=["Model" "ValidationSubjectAccuracy" "TestAccuracy" "MacroF1"]);
disp(summaryTable);
[~, bestIdx] = max(valAcc);
bestModel = labels(bestIdx);
Cb = C{bestIdx};
fprintf("Best model (highest validation-subject accuracy): %s (%.2f%%)\n", bestModel, valAcc(bestIdx));
%%
%[text] ## 5. The three most frequent confusions of the best model
%[text] All 30 off-diagonal cells of the best model's confusion matrix are sorted by count. The table lists the three largest, each as (true activity, predicted activity, count), with its share of all the model's errors.
isOff = ~eye(numel(classNames));
[ti, pj] = find(isOff);
counts = Cb(sub2ind(size(Cb), ti, pj));
allConf = table(string(classNames(ti)), string(classNames(pj)), counts, ...
    VariableNames=["TrueActivity" "PredictedActivity" "Count"]);
allConf = sortrows(allConf, "Count", "descend");   % stable sort: ties keep class order
nErrors = sum(Cb(isOff));
topConfusions = allConf(1:3, :);
topConfusions.ShareOfErrors = round(100 * topConfusions.Count / nErrors, 1);
topConfusions = addvars(topConfusions, (1:3)', Before=1, NewVariableNames="Rank");

fprintf("%s: %d misclassified test windows out of %d.\n", bestModel, nErrors, numel(YTest));
disp(topConfusions);
fprintf("The top three confusions account for %.1f%% of all errors.\n", sum(topConfusions.ShareOfErrors));
writetable(topConfusions, fullfile(resDir, "p5_step3_top_confusions.csv"));
%%
%[text] ## 6. Compare with the Phase 3 hypotheses
%[text] The two hypotheses written in Phase 3 (Section 8, Question 4) were:
%[text] - **Hypothesis A:** Sitting and standing will be the most frequently confused pair, because both are nearly motionless and have a similar gravity direction (Figures 3 and 4).
%[text] - **Hypothesis B:** Walking upstairs will be confused with walking more often than with walking downstairs, because the motion amounts of walking and walking upstairs overlap almost completely in Figure 3, while walking downstairs has a visibly higher motion level. \
%[text] A pair is counted in both directions (for example, sitting predicted as standing plus standing predicted as sitting). Hypothesis B is also checked in one direction, using only the true walking-upstairs windows.
idx = @(name) find(strcmp(classNames, name));
sit = idx("sitting"); sta = idx("standing");
wlk = idx("walking"); up = idx("walking upstairs"); dn = idx("walking downstairs");
assert(all(~cellfun(@isempty, {sit sta wlk up dn})), "Unexpected activity names.");

pairCount = @(M, a, b) M(a, b) + M(b, a);
Spair = triu(Cb + Cb', 1);                   % each unordered pair once
[topPairCount, kPair] = max(Spair, [], "all", "linear");
[pa, pb] = ind2sub(size(Spair), kPair);
topPairName = string(classNames(pa)) + " / " + string(classNames(pb));

% Hypothesis A
sitStand = pairCount(Cb, sit, sta);
if isequal(sort([pa pb]), sort([sit sta]))
    verdictA = "Supported";
else
    verdictA = "Not supported";
end
evLinesA = [string(sprintf("Sitting/standing pair: %d windows (sitting->standing %d, standing->sitting %d).", ...
                     sitStand, Cb(sit, sta), Cb(sta, sit)))
            string(sprintf("Most confused pair overall: %s (%d windows).", topPairName, topPairCount))];
evidenceA = join(evLinesA, " ");

% Hypothesis B
upW_row = Cb(up, wlk);   upDn_row = Cb(up, dn);
upW_pair = pairCount(Cb, up, wlk);   upDn_pair = pairCount(Cb, up, dn);
rowHolds = upW_row > upDn_row;   pairHolds = upW_pair > upDn_pair;
if rowHolds && pairHolds
    verdictB = "Supported";
elseif rowHolds || pairHolds
    verdictB = "Partly supported";
else
    verdictB = "Not supported";
end
evLinesB = [string(sprintf("True walking upstairs predicted as walking: %d, as walking downstairs: %d.", upW_row, upDn_row))
            string(sprintf("Both directions: upstairs/walking %d vs upstairs/downstairs %d.", upW_pair, upDn_pair))];
evidenceB = join(evLinesB, " ");

hypotheses = table(["A: sitting/standing is the most confused pair"; ...
                    "B: upstairs confused with walking more than with downstairs"], ...
                   [evidenceA; evidenceB], [verdictA; verdictB], ...
                   VariableNames=["Hypothesis" "Evidence" "Verdict"]);
fprintf("Hypothesis check for %s:\n", bestModel);
evLines = {evLinesA, evLinesB};            % printed line by line so nothing is cut off in the PDF
for h = 1:height(hypotheses)
    fprintf("\n%s\n  Evidence:\n", hypotheses.Hypothesis(h));
    fprintf("    %s\n", evLines{h});
    fprintf("  Verdict: %s\n", hypotheses.Verdict(h));
end
writetable(hypotheses, fullfile(resDir, "p5_step3_hypotheses.csv"));

% Are the hypothesized pairs among the top three confusions?
inTop = @(a, b) any((topConfusions.TrueActivity == a & topConfusions.PredictedActivity == b) | ...
                    (topConfusions.TrueActivity == b & topConfusions.PredictedActivity == a));
fprintf("\nSitting/standing in the top three: %s\n", yesNo(inTop("sitting", "standing")));
fprintf("Walking upstairs/walking in the top three: %s\n", yesNo(inTop("walking upstairs", "walking")));
fprintf("Walking upstairs/walking downstairs in the top three: %s\n", yesNo(inTop("walking upstairs", "walking downstairs")));
%%
%[text] ## 7. The same hypothesis counts for all three models (supporting evidence)
%[text] This table shows whether the confusion pattern belongs only to the best model or is shared by all three. Counts include both directions of each pair. Each row is one pair of activities and each column one model, so the table fits the page width.
assert(isequal(classNames(1:3), {'walking'; 'walking upstairs'; 'walking downstairs'}), ...
       "Dynamic/static count assumes the three walking classes come first.");
pairCounts = [cellfun(@(M) pairCount(M, sit, sta), C)
              cellfun(@(M) pairCount(M, up, wlk),  C)
              cellfun(@(M) pairCount(M, up, dn),   C)
              cellfun(@(M) pairCount(M, wlk, dn),  C)
              cellfun(@(M) sum(M(1:3, 4:6), "all") + sum(M(4:6, 1:3), "all"), C)
              cellfun(@(M) sum(M(~eye(size(M)))), C)];
pairs = array2table(pairCounts, VariableNames=codes, ...
    RowNames=["Sitting/standing" "Upstairs/walking" "Upstairs/downstairs" ...
              "Walking/downstairs" "Dynamic/static (any)" "All errors"]);
disp(pairs);
%%
%[text] ## 8. Save the results for the Project Lead
save(fullfile(resDir, "p5_step3_confusion.mat"), "C", "classNames", "labels", "summaryTable", ...
     "bestModel", "bestIdx", "topConfusions", "allConf", "hypotheses", "pairs");
fprintf("Saved in results/:\n  p5_step3_confusion.mat\n  p5_step3_top_confusions.csv\n" + ...
        "  p5_step3_hypotheses.csv\n  p5_step3_confusion_H0/H1/H2 (.png and .csv)\n");
%%
%[text] ## 9. Discussion (for the report)
%[text] **Top confusions of the best model.** H2 (LSTM) was chosen as the best model because it had the highest validation-subject accuracy (96.62%). It misclassified 299 of the 2,947 test windows. Its three most frequent confusions are sitting predicted as standing (180 windows, 60.2% of all errors), walking predicted as walking downstairs (31, 10.4%), and standing predicted as sitting (28, 9.4%). Together they account for 80.0% of the errors. The sitting-to-standing error alone means that H2 recovers only 303 of the 491 sitting windows (recall 61.7%), and because so many sitting windows are labeled standing, the precision of standing drops to 73.7%.
%[text] **Hypothesis A (supported).** Sitting and standing are the most confused pair for H2: 208 windows in both directions, which is 69.6% of all its errors. The pair is also the most confused one for H1 (98 windows), but not for H0, where upstairs/walking is larger (223 vs 159). This matches Figures 3 and 4. Both postures are nearly motionless, so the amount of motion cannot separate them, and with the phone at the waist the only difference is a small tilt of the gravity vector (about 0.2 to 0.3 g on the y and z axes). The H2 errors are strongly one-sided (180 sitting-to-standing against 28 standing-to-sitting), so the network tends to call an upright, motionless window "standing" when the tilt is small; this suggests the small gravity difference does not transfer well from the training subjects to some test subjects.
%[text] **Hypothesis B (not supported for the best model).** For H2, true walking-upstairs windows were predicted as walking downstairs more often than as walking (16 vs 4), and the pair totals point the same way (upstairs/downstairs 17 vs upstairs/walking 13). These counts are very small, however, so they show only that H2 rarely confuses walking upstairs with anything, not a clear preference. The hypothesis does hold strongly for H0 (223 vs 78), and not for H1 (28 vs 49). This pattern is consistent with how the hypothesis was formed: it was based on Figure 3, which shows only the amount of motion, and that is essentially the information H0 uses. H1 and H2 also see the shape and rhythm of the signals, and walking upstairs and walking downstairs share the same stair-stepping rhythm, so once the amount of motion is no longer the main cue, the two stair activities become the closer pair.
%[text] **A confusion that was not hypothesized.** H2 predicted 18 laying windows as walking upstairs, and 26 of its errors cross between static and dynamic activities, compared with only 2 for H0 and 3 for H1. Laying should be easy to recognize because gravity moves to the y and z axes (Figure 4), so these errors are unexpected; they are worth inspecting as error examples in Step 6.
%[text] **Caution (Step 2).** These counts come from only 9 test subjects. Differences of a few windows between two cells or between two models, such as the 13 vs 17 in Hypothesis B, should not be treated as meaningful.
%%
%[text] ## Local functions (must stay at the end of the script)
function y = alignLabels(y, classNames, name)
    % Converts predictions to categorical with exactly the class order of YTest
    y = categorical(string(y(:)), classNames);
    assert(~any(isundefined(y)), "%s contains labels that are not activity names.", name);
end

function p = toPercent(v)
    % Accepts a fraction (0.966) or a percentage (96.6), returns a percentage
    if iscell(v), v = v{1}; end
    if isstring(v) || ischar(v), v = str2double(v); end
    p = double(v);
    if p <= 1, p = 100 * p; end
end

function m = macroF1Percent(M)
    % Unweighted mean of the per-class F1 scores, in percent
    TP = diag(M);
    precision = TP ./ sum(M, 1)';
    recall    = TP ./ sum(M, 2);
    f1 = 2 * precision .* recall ./ (precision + recall);
    f1(isnan(f1)) = 0;
    m = 100 * mean(f1);
end

function s = yesNo(tf)
    if tf, s = "yes"; else, s = "no"; end
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
