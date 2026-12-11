%[text] # CpE-IPC 311 Final Project - Phase 4: MODEL H0 (Simple Statistics)
%[text] Owner: Role 3 (Data Analyst). Reviewer: Role 5 (Deep Learning Modeler).
%[text] In this phase I built Model H0, which classifies each window using only 18 simple statistics: the mean and standard deviation of each of the 9 raw channels. This live script trains three reproducible baseline models, evaluates them on held-out validation subjects, records the settings, and makes the single final test-set prediction.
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
fprintf("T0train: %d rows | T0val: %d rows | T0test: %d rows\n", height(T0train), height(T0val), height(T0test)); %[output:0fe600b2]

%%
%[text] ## 2. H0 model definitions and the evaluation protocol
%[text] Section 9.1 requires two separate measurements. The five-fold score
%[text] below reproduces the Classification Learner app's random-window
%[text] cross-validation for the settings log. It is not used for selection.
%[text] Selection is made only from accuracy on the four subject-held-out
%[text] validation subjects, and the test subjects are used once at the end.
predictorNames = T0train.Properties.VariableNames(1:18);
Xtrain = T0train(:, predictorNames);
ytrain = T0train.Activity;
cvp = cvpartition(ytrain, "KFold", 5);

candNames = ["mEnsemble" "mSVM" "mKNN" "mNeural"]';
modelType = ["Ensemble" "SVM" "KNN" "Neural Network"]';
settings = [ ...
    "Bagged trees: 30 learners, max splits 5989"; ...
    "Quadratic ECOC SVM: polynomial order 2, box constraint 1, standardized predictors"; ...
    "Fine KNN: 1 neighbor, Euclidean distance, equal weight, standardized predictors"; ...
    "Feedforward neural network: one 30-unit hidden layer, standardized predictors" ];

models = cell(numel(candNames), 1);
appCVAccuracy = NaN(numel(candNames), 1);
valSubjectAccuracy = NaN(numel(candNames), 1);

for i = 1:numel(candNames)
    models{i} = trainH0Model(i, Xtrain, ytrain);
    appCVAccuracy(i) = windowCVAccuracy(i, Xtrain, ytrain, cvp);
    yval = predict(models{i}, T0val(:, predictorNames));
    valSubjectAccuracy(i) = 100 * mean(yval == T0val.Activity);
end

[~, bestIdx] = max(valSubjectAccuracy, [], "omitnan");
selected = false(numel(candNames), 1);
selected(bestIdx) = true;
settingsLog = table(candNames, modelType, settings, appCVAccuracy, ...
    valSubjectAccuracy, selected, ...
    VariableNames=["Variable" "Type" "Settings" "AppCVAccuracy" ...
    "ValSubjectAccuracy" "Selected"]);
disp(sortrows(settingsLog, "ValSubjectAccuracy", "descend")); %[output:21944404]
writetable(settingsLog, fullfile(resDir, "settings_log_H0.csv"));
bestModelName = candNames(bestIdx);
fprintf("Selected by validation-subject accuracy: %s (%.2f%%)\n", ... %[output:group:2f4ce681] %[output:8d1555db]
    bestModelName, valSubjectAccuracy(bestIdx)); %[output:group:2f4ce681] %[output:8d1555db]

%%
%[text] ## 4. Finalize the selected model
%[text] The selected model is the candidate with the highest validation-subject accuracy. The fitted MATLAB ClassificationEnsemble is saved as `results/modelH0.mat` together with the final predictions, so the result can be reused without retraining.

%%
%[text] ## 5. Final test-set prediction (use once)
%[text] Only after fixing the model from validation did I use the test set. The script predicts the test windows once and saves `results/yfitH0.mat`. The file-existence guard prevents accidental second-use of the test set for tuning.
yfitFile = fullfile(resDir, "yfitH0.mat");
modelFile = fullfile(resDir, "modelH0.mat");
predictorFile = fullfile(root, "scripts", "predictH0.m");
hasFinalizedModel = false;
if isfile(modelFile)
    oldModel = load(modelFile, "predictorNames", "settingsLog");
    hasFinalizedModel = isfield(oldModel, "predictorNames") && ...
        isfield(oldModel, "settingsLog");
end
runFinalTest = ~isfile(yfitFile) || ~hasFinalizedModel || ~isfile(predictorFile);
% bestModelName was selected above using validation subjects.

if runFinalTest %[output:group:4fc19ceb]
    assert(strlength(bestModelName) > 0, "Set bestModelName first.");
    trainedModel = models{bestIdx};
    save(modelFile, "trainedModel", "predictorNames", "bestModelName", ...
        "settingsLog");
    yfitH0 = predict(trainedModel, T0test(:, predictorNames));  % final test prediction
    yfitH0 = yfitH0(:);
    save(yfitFile, "yfitH0");
    fprintf("Saved yfitH0 (%d predictions). Test accuracy: %.2f%%n", ...
        numel(yfitH0), 100*mean(yfitH0 == T0test.Activity));
else
    disp("Final test prediction already finalized; no second test evaluation was run."); %[output:2d8f342d]
end %[output:group:4fc19ceb]

%%
%[text] ## 6. Exported predictor function
%[text] `scripts/predictH0.m` is the reusable generated-function equivalent
%[text] requested in Section 9.2. It loads the selected model and predicts
%[text] from a table containing the same 18 statistic columns.

function mdl = trainH0Model(i, X, y)
switch i
    case 1
        mdl = fitcensemble(X, y, Method="Bag", NumLearningCycles=30, ...
            Learners=templateTree(MaxNumSplits=5989));
    case 2
        mdl = fitcecoc(X, y, Learners=templateSVM(...
            KernelFunction="polynomial", PolynomialOrder=2, ...
            BoxConstraint=1, Standardize=true));
    case 3
        mdl = fitcknn(X, y, NumNeighbors=1, Distance="euclidean", ...
            DistanceWeight="equal", Standardize=true);
    case 4
        mdl = fitcnet(X, y, LayerSizes=30, Standardize=true);
end
end

function acc = windowCVAccuracy(i, X, y, cvp)
yhat = categorical(strings(height(X), 1), categories(y));
for fold = 1:cvp.NumTestSets
    tr = training(cvp, fold);
    te = test(cvp, fold);
    mdl = trainH0Model(i, X(tr, :), y(tr));
    yhat(te) = predict(mdl, X(te, :));
end
acc = 100 * mean(yhat == y);
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
%[output:0fe600b2]
%   data: {"dataType":"text","outputData":{"text":"T0train: 5990 rows | T0val: 1362 rows | T0test: 2947 rows\n","truncated":false}}
%---
%[output:21944404]
%   data: {"dataType":"text","outputData":{"text":"     <strong>Variable<\/strong>            <strong>Type<\/strong>                                               <strong>Settings<\/strong>                                          <strong>AppCVAccuracy<\/strong>    <strong>ValSubjectAccuracy<\/strong>    <strong>Selected<\/strong>\n    <strong>___________<\/strong>    <strong>________________<\/strong>    <strong>___________________________________________________________________________________<\/strong>    <strong>_____________<\/strong>    <strong>__________________<\/strong>    <strong>________<\/strong>\n\n    \"mEnsemble\"    \"Ensemble\"          \"Bagged trees: 30 learners, max splits 5989\"                                              96.611              87.151           true   \n    \"mNeural\"      \"Neural Network\"    \"Feedforward neural network: one 30-unit hidden layer, standardized predictors\"           95.843              86.784           false  \n    \"mSVM\"         \"SVM\"               \"Quadratic ECOC SVM: polynomial order 2, box constraint 1, standardized predictors\"       95.459              81.645           false  \n    \"mKNN\"         \"KNN\"               \"Fine KNN: 1 neighbor, Euclidean distance, equal weight, standardized predictors\"         92.254              78.634           false  \n\n","truncated":false}}
%---
%[output:8d1555db]
%   data: {"dataType":"text","outputData":{"text":"Selected by validation-subject accuracy: mEnsemble (87.15%)\n","truncated":false}}
%---
%[output:2d8f342d]
%   data: {"dataType":"text","outputData":{"text":"Final test prediction already finalized; no second test evaluation was run.\n","truncated":false}}
%---
