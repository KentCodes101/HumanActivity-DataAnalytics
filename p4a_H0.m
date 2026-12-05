%[text] # CpE-IPC 311 Final Project - Phase 4: MODEL H0 (Simple Statistics)
%[text] Owner: Role 3 (Data Analyst). Reviewer: Role 5 (Deep Learning Modeler).
%[text] In this phase I built Model H0, which classifies each window using only 18 simple statistics: the mean and standard deviation of each of the 9 raw channels. This live script trains three reproducible baseline models, evaluates them on held-out validation subjects, records the settings, and makes the single final test-set prediction.
clear; clc;
rng(311);                                   % persistent rule: repeatable randomness

%%
%[text] ## 1. Load the H0 tables from Phase 3
%[text] I started from the three tables I built in Phase 3 (`T0train`, `T0val`, `T0test`). I checked that each has 18 statistics plus the `Activity` column, and that the activity classes are the same in every table.
try   % mfilename is unreliable in live scripts, so ask the editor
    here = fileparts(matlab.desktop.editor.getActiveFilename);
catch
    here = '';
end
if isempty(here), here = pwd; end
[~, folderName] = fileparts(here);
if strcmpi(folderName, "scripts")
    root = fileparts(here);
else
    root = here;
end
resDir = fullfile(root, "results");

load(fullfile(resDir, "h0_tables.mat"));    % T0train, T0val, T0test
assert(width(T0train) == 19 && width(T0val) == 19 && width(T0test) == 19, "Each H0 table needs 18 statistics + Activity.");
assert(iscategorical(T0train.Activity) && isequal(categories(T0train.Activity), categories(T0val.Activity)), "Activity must be categorical with the same classes.");
fprintf("T0train: %d rows | T0val: %d rows | T0test: %d rows\n", height(T0train), height(T0val), height(T0test));

%%
%[text] ## 2. H0 model definitions
%[text] The three baselines below replace dependence on a live Classification Learner session. All models use the same 18 H0 predictors and are trained only on `T0train`. Model selection uses `T0val`, whose subjects are held out from training.

%%
%[text] ## 3. Settings log and validation-subject accuracy
%[text] I train three reproducible H0 baselines here so the script does not depend on a live Classification Learner workspace. AppCVAccuracy is left as NaN because these models are selected using subject-held-out validation, not random window cross-validation.
candNames = ["mEnsemble" "mSVM" "mKNN"];
modelType = ["Bagged Trees" "Quadratic SVM" "Fine KNN"];
settings  = ["30 bagged trees, max splits 5989" "quadratic kernel, box constraint 1" "1 neighbor, Euclidean distance, equal weight, standardized predictors"];
cvAcc     = NaN(1, 3);

Xtrain = T0train(:, 1:18); ytrain = T0train.Activity;
mEnsemble = fitcensemble(Xtrain, ytrain, Method="Bag", NumLearningCycles=30, Learners=templateTree(MaxNumSplits=5989));
mSVM = fitcecoc(Xtrain, ytrain, Learners=templateSVM(KernelFunction="polynomial", PolynomialOrder=2, BoxConstraint=1, Standardize=true));
mKNN = fitcknn(Xtrain, ytrain, NumNeighbors=1, Distance="euclidean", DistanceWeight="equal", Standardize=true);
models = {mEnsemble, mSVM, mKNN};

n = numel(candNames);
valAcc = NaN(1, n);
for i = 1:n
    yval = predict(models{i}, T0val(:, 1:18));                         % validation subjects only
    valAcc(i) = 100 * mean(yval == T0val.Activity);
end
settingsLog = table(candNames', modelType', settings', cvAcc', valAcc', ...
    VariableNames=["Variable" "Type" "Settings" "AppCVAccuracy" "ValSubjectAccuracy"]);
[~, bestIdx] = max(valAcc, [], "omitnan");
settingsLog = sortrows(settingsLog, "ValSubjectAccuracy", "descend");
disp(settingsLog)
writetable(settingsLog, fullfile(resDir, "settings_log_H0.csv"));
bestModelName = candNames(bestIdx);
fprintf("Highest validation-subject accuracy: %s (%.2f%%)\n", bestModelName, valAcc(bestIdx));

%%
%[text] ## 4. Finalize the selected model
%[text] The selected model is the candidate with the highest validation-subject accuracy. The fitted MATLAB ClassificationEnsemble is saved as `results/modelH0.mat` together with the final predictions, so the result can be reused without retraining.

%%
%[text] ## 5. Final test-set prediction (use once)
%[text] Only after fixing the model from validation did I use the test set. The script predicts the test windows once and saves `results/yfitH0.mat`. The file-existence guard prevents accidental second-use of the test set for tuning.
yfitFile = fullfile(resDir, "yfitH0.mat");
runFinalTest = ~isfile(yfitFile);       % run automatically only if not finalized
% bestModelName was selected above using validation subjects.

if runFinalTest
    assert(strlength(bestModelName) > 0, "Set bestModelName first.");
    trainedModel = models{bestIdx};
    yfitH0 = predict(trainedModel, T0test(:, 1:18));            % the one and only test prediction
    yfitH0 = yfitH0(:);
    save(yfitFile, "yfitH0");
    save(fullfile(resDir, "modelH0.mat"), "trainedModel");
    fprintf("Saved yfitH0 (%d predictions). Test accuracy: %.2f%%\n", numel(yfitH0), 100*mean(yfitH0 == T0test.Activity));
else
    disp("Final test prediction skipped (runFinalTest = false).");
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline"}
%---
