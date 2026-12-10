%[text] # CpE-IPC 311 Final Project - Phase 5, Step 4: Analyze Per-Subject Accuracy
%[text] Human Activity Recognition from Smartphone Sensors
%[text] Owner: Role 2 (Data Engineer). Reviewer: Role 4 (Classical ML Modeler).
%[text] This step computes the test accuracy of each of the 9 test subjects for the best model, plots them as a bar chart, and reports the lowest and highest values. It also reports the spread of the per-subject accuracies, which Step 2 needs to judge whether a difference between two models is meaningful.
%[text] Inputs (nothing is retrained and no model is run on the test set here):
%[text] - `results/phase2_data.mat` (YTest and subjTest, the subject of every test window, from Phase 2)
%[text] - `results/yfitH0.mat`, `results/yfitH1.mat`, `results/yfitH2.mat` (saved test-set predictions, from Phase 4)
%[text] - `results/p5_step3_confusion.mat` (the best model chosen in Step 3, so both steps analyze the same model) \
%[text] Outputs: `results/p5_step4_per_subject.png`, `results/p5_step4_per_subject.csv`, `results/p5_step4_per_subject_all_models.csv`, and `results/p5_step4_per_subject.mat` for the Project Lead.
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

required = ["phase2_data.mat" "yfitH0.mat" "yfitH1.mat" "yfitH2.mat" "p5_step3_confusion.mat"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));
%%
%[text] ## 2. Load the labels, the subject IDs, and the predictions
%[text] `subjTest` gives the subject number of every test window, in the same order as `YTest` and the predictions. The best model is read from the Step 3 results, and its overall test accuracy is checked against the Step 3 summary table so the two steps cannot disagree.
P = load(fullfile(resDir, "phase2_data.mat"), "YTest", "subjTest");
YTest = P.YTest(:);
subjTest = P.subjTest(:);
classNames = categories(YTest);
assert(numel(subjTest) == numel(YTest), "subjTest and YTest have different lengths.");
subjects = unique(subjTest);
assert(numel(subjects) == 9, "Expected 9 test subjects, found %d.", numel(subjects));
if isfile(fullfile(resDir, "split.mat"))   % same test subjects as the Phase 2 split
    S = load(fullfile(resDir, "split.mat"), "testSubjects");
    assert(isequal(subjects, sort(S.testSubjects(:))), "Test subjects differ from split.mat.");
end

S3 = load(fullfile(resDir, "p5_step3_confusion.mat"), "bestIdx", "labels", "summaryTable");
codes = ["H0" "H1" "H2"];
labels = S3.labels;
bestIdx = S3.bestIdx;
bestModel = labels(bestIdx);

yfit = cell(1, 3);
for k = 1:3
    varName = "yfit" + codes(k);
    L = load(fullfile(resDir, varName + ".mat"), varName);
    yfit{k} = alignLabels(L.(varName), classNames, varName);
    assert(numel(yfit{k}) == numel(YTest), "%s has the wrong number of predictions.", varName);
end
bestPred = yfit{bestIdx};
overallAcc = 100 * mean(bestPred == YTest);
assert(abs(overallAcc - S3.summaryTable.TestAccuracy(bestIdx)) < 1e-9, ...
       "Overall accuracy differs from the Step 3 summary table.");
fprintf("Best model (from Step 3): %s\n", bestModel);
fprintf("Overall test accuracy: %.2f%% on %d windows from subjects %s\n", ...
        overallAcc, numel(YTest), mat2str(subjects'));
%%
%[text] ## 3. Test accuracy of each test subject (best model)
%[text] For each subject s, the accuracy is the number of that subject's windows predicted correctly divided by the number of that subject's windows. The per-subject counts must add up to the overall totals.
nWin  = arrayfun(@(s) sum(subjTest == s), subjects);
nCorr = arrayfun(@(s) sum(bestPred(subjTest == s) == YTest(subjTest == s)), subjects);
acc   = 100 * nCorr ./ nWin;
assert(sum(nWin) == numel(YTest) && sum(nCorr) == sum(bestPred == YTest), ...
       "Per-subject counts do not add up to the overall totals.");

perSubject = table(subjects, nWin, nCorr, nWin - nCorr, round(acc, 2), ...
    VariableNames=["Subject" "Windows" "Correct" "Errors" "AccuracyPct"]);
disp(perSubject);
writetable(perSubject, fullfile(resDir, "p5_step4_per_subject.csv"));

[lowAcc, iLow]   = min(acc);
[highAcc, iHigh] = max(acc);
spreadRange = highAcc - lowAcc;
spreadSD    = std(acc);
fprintf("Lowest:  subject %d, %.2f%% (%d of %d windows correct)\n", ...
        subjects(iLow), lowAcc, nCorr(iLow), nWin(iLow));
fprintf("Highest: subject %d, %.2f%% (%d of %d windows correct)\n", ...
        subjects(iHigh), highAcc, nCorr(iHigh), nWin(iHigh));
fprintf("Spread: range %.2f points, standard deviation %.2f points\n", spreadRange, spreadSD);
fprintf("Mean of the 9 subject accuracies: %.2f%% (overall, window-weighted: %.2f%%)\n", ...
        mean(acc), overallAcc);
%%
%[text] ## 4. Bar chart of per-subject accuracy
%[text] One bar per test subject. The lowest subject is drawn in orange, the highest in green, and the dashed line marks the overall test accuracy. The vertical axis starts at 0 so that the bar heights are not exaggerated. Each value is written inside its bar and the dashed line is named in the legend, so no label overlaps the line.
f = figure(Position=[100 100 900 500]);
x = categorical(string(subjects));
x = reordercats(x, string(subjects));
b = bar(x, acc, FaceColor="flat");
b.CData = repmat([0.30 0.55 0.85], numel(subjects), 1);
b.CData(iLow, :)  = [0.85 0.33 0.10];
b.CData(iHigh, :) = [0.20 0.65 0.30];
hold on
hLine = yline(overallAcc, "--k", LineWidth=1.2, ...
              DisplayName=sprintf("Overall test accuracy (%.1f%%)", overallAcc));
text(b.XEndPoints, 4 * ones(size(acc)), compose("%.1f", acc), ...
     HorizontalAlignment="center", VerticalAlignment="bottom", ...
     FontSize=10, FontWeight="bold", Color="w");
hold off
ylim([0 115]); grid on
legend(hLine, Location="northwest");
xlabel("Test subject ID"); ylabel("Test accuracy (%)");
title(bestModel + ": test accuracy per subject");
subtitle(sprintf("Lowest: subject %d (%.1f%%), orange | Highest: subject %d (%.1f%%), green", ...
         subjects(iLow), lowAcc, subjects(iHigh), highAcc));
exportgraphics(f, fullfile(resDir, "p5_step4_per_subject.png"), Resolution=200);
%[text] **Figure (per-subject accuracy).** Test accuracy of the best model for each of the 9 test subjects. The dashed line is the overall test accuracy over all 2,947 test windows; orange marks the lowest subject and green the highest.
%%
%[text] ## 5. Where each subject's errors come from
%[text] For each subject, the table gives the most frequent confusion and how many of the subject's errors are between sitting and standing (the main confusion found in Step 3). This shows whether a low accuracy comes from one activity pair or from errors spread over many activities.
sit = find(strcmp(classNames, "sitting"));
sta = find(strcmp(classNames, "standing"));
mainConf = strings(numel(subjects), 1);
mainCount = zeros(numel(subjects), 1);
sitStand = zeros(numel(subjects), 1);
for i = 1:numel(subjects)
    m = subjTest == subjects(i);
    Cs = confusionmat(YTest(m), bestPred(m), Order=classNames);
    sitStand(i) = Cs(sit, sta) + Cs(sta, sit);
    Cs(logical(eye(numel(classNames)))) = 0;
    [mainCount(i), k] = max(Cs, [], "all", "linear");
    [r, c] = ind2sub(size(Cs), k);
    if mainCount(i) > 0
        mainConf(i) = string(classNames(r)) + " -> " + string(classNames(c));
    else
        mainConf(i) = "(no errors)";
    end
end
errorSources = table(subjects, nWin - nCorr, mainConf, mainCount, sitStand, ...
    VariableNames=["Subject" "Errors" "MostFrequentConfusion" "Count" "SitStandErrors"]);
disp(errorSources);
mLow = subjTest == subjects(iLow);
CLow = confusionmat(YTest(mLow), bestPred(mLow), Order=classNames);
offLow = ~eye(numel(classNames));
[tr, pr] = find(offLow & CLow > 0);
lowConf = table(string(classNames(tr)), string(classNames(pr)), CLow(sub2ind(size(CLow), tr, pr)), ...
    VariableNames=["TrueActivity" "PredictedActivity" "Count"]);
lowConf = sortrows(lowConf, "Count", "descend");
fprintf("All confusions of subject %d (lowest), %d errors in total:\n", subjects(iLow), sum(CLow(offLow)));
disp(lowConf);
totalSitStand = sum(sitStand);
fprintf("Subject %d (lowest) has %d of the %d sitting/standing errors (%.1f%%).\n", ...
        subjects(iLow), sitStand(iLow), totalSitStand, 100 * sitStand(iLow) / max(totalSitStand, 1));
%%
%[text] ## 6. Per-subject accuracy of all three models (for Step 2)
%[text] Step 2 says not to claim that one model is better on the basis of a difference smaller than the spread of the per-subject accuracies from this step. The spread used here is the range of the best model's per-subject accuracies. Because one unusual subject can make the range very wide, a second check is added: the two models are compared subject by subject (a paired comparison). A model whose advantage is smaller than the range but appears on every one of the 9 subjects is reported as consistently better; otherwise no winner is claimed.
accAll = zeros(numel(subjects), 3);
for k = 1:3
    accAll(:, k) = arrayfun(@(s) 100 * mean(yfit{k}(subjTest == s) == YTest(subjTest == s)), subjects);
end
allModels = array2table(round(accAll, 2), VariableNames=codes);
allModels = addvars(allModels, subjects, Before=1, NewVariableNames="Subject");
disp(allModels);
writetable(allModels, fullfile(resDir, "p5_step4_per_subject_all_models.csv"));

spreadTable = table(codes', min(accAll)', max(accAll)', (max(accAll) - min(accAll))', std(accAll)', ...
    VariableNames=["Model" "LowestPct" "HighestPct" "RangePts" "SDPts"]);
disp(spreadTable);

testAccAll = 100 * cellfun(@(y) mean(y == YTest), yfit);
pairsIdx = [1 2; 1 3; 2 3];
for p = 1:size(pairsIdx, 1)
    a = pairsIdx(p, 1); c = pairsIdx(p, 2);
    d = testAccAll(c) - testAccAll(a);
    winsA = sum(accAll(:, a) > accAll(:, c));
    winsC = sum(accAll(:, c) > accAll(:, a));
    pd = accAll(:, c) - accAll(:, a);           % paired per-subject differences
    if d >= 0, leader = codes(c); else, leader = codes(a); end
    if abs(d) >= spreadRange
        verdict = "Larger than the per-subject range: " + leader + " is better.";
    elseif winsA == numel(subjects) || winsC == numel(subjects)
        verdict = "Smaller than the range, but " + leader + ...
                  " is better on all " + numel(subjects) + " subjects: consistent advantage.";
    else
        verdict = "Smaller than the range and not consistent across subjects: do not claim a winner.";
    end
    fprintf("\n%s vs %s: test accuracy %.2f%% vs %.2f%% (difference %.2f points)\n", ...
            codes(a), codes(c), testAccAll(a), testAccAll(c), abs(d));
    fprintf("  Subjects won: %s %d, %s %d, tied %d (of %d)\n", ...
            codes(a), winsA, codes(c), winsC, numel(subjects) - winsA - winsC, numel(subjects));
    fprintf("  Per-subject difference (%s minus %s): mean %.2f, min %.2f, max %.2f points\n", ...
            codes(c), codes(a), mean(pd), min(pd), max(pd));
    fprintf("  Verdict: %s\n", verdict);
end
fprintf("\n(Per-subject range of %s used for the comparison: %.2f points.)\n", bestModel, spreadRange);
%%
%[text] ## 7. Save the results for the Project Lead
save(fullfile(resDir, "p5_step4_per_subject.mat"), "perSubject", "subjects", "acc", ...
     "lowAcc", "highAcc", "iLow", "iHigh", "spreadRange", "spreadSD", "overallAcc", ...
     "bestModel", "bestIdx", "errorSources", "allModels", "spreadTable");
fprintf("Saved in results/:\n  p5_step4_per_subject.png\n  p5_step4_per_subject.csv\n" + ...
        "  p5_step4_per_subject_all_models.csv\n  p5_step4_per_subject.mat\n");
%%
%[text] ## 8. Summary (for the report)
%[text] The sentences below are generated from the results above, so they always match the numbers in this file.
fprintf("%s reached a test accuracy of %.2f%% overall, but its accuracy\n", bestModel, overallAcc);
fprintf("varied from %.2f%% (subject %d) to %.2f%% (subject %d) across the\n", ...
        lowAcc, subjects(iLow), highAcc, subjects(iHigh));
fprintf("9 test subjects, a range of %.2f points (standard deviation %.2f).\n", spreadRange, spreadSD);
fprintf("The most frequent error of the lowest subject was %s (%d windows),\n", ...
        mainConf(iLow), mainCount(iLow));
fprintf("out of %d errors for that subject.\n", nWin(iLow) - nCorr(iLow));
others = setdiff(1:3, bestIdx);
fprintf("On subject %d, %s scored %.2f%% and %s scored %.2f%%.\n", subjects(iLow), ...
        codes(others(1)), accAll(iLow, others(1)), codes(others(2)), accAll(iLow, others(2)));
fprintf("Without subject %d, the mean accuracy of %s over the other 8 subjects is %.2f%%.\n", ...
        subjects(iLow), codes(bestIdx), mean(acc(setdiff(1:numel(acc), iLow))));
%[text] **Interpretation.** The same model performs very differently on different people. The test subjects were never seen during training, and each person sits, stands, and walks in a slightly different way and wears the phone with a slightly different tilt at the waist. This matters most for activities that are separated only by small differences, such as sitting and standing, which differ only by a small tilt of the gravity vector (Figure 4). Because the test set contains only 9 subjects, a single unusual person can move the overall test accuracy by several points, so the per-subject results above are the yardstick that Step 2 uses for comparing models.
%%
%[text] ## Local functions (must stay at the end of the script)
function y = alignLabels(y, classNames, name)
    % Converts predictions to categorical with exactly the class order of YTest
    y = categorical(string(y(:)), classNames);
    assert(~any(isundefined(y)), "%s contains labels that are not activity names.", name);
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
