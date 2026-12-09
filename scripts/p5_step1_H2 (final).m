%[text] # CpE-IPC 311 Final Project - Phase 5, Step 1: Compute the metrics for H2 (LSTM)
%[text] Owner: Role 5 (Deep Learning Modeler). Reviewer: Role 2 (Data Engineer).
%[text] Uses the saved test-set predictions `results/yfitH2.mat` from Phase 4. Nothing is retrained and the network is never run on the test set here.
%[text] Produces: `results/metrics_H2.csv` (the H2 row of Table 10), `results/per_class_metrics_H2.csv`
%[text] This section converts the finalized H2 predictions into the metrics required by Phase 5. The test set contains windows from nine held-out subjects. The saved predictions are compared with the true labels from Phase 2 using the activity class order learned during H2 training.
%[text] The calculations below report one row for H2 in the project metrics table and one row for each activity in the per-class table. The test predictions are loaded only; this script does not retrain the LSTM or select new settings.
rng(311);                                   % persistent rule: repeatable randomness

%%
%[text] ## 1. Locate the project and load the saved results
%[text] The script resolves the project root from its own location. A fallback is included for MATLAB Live Editor temporary copies, so the results are always read from the project `results` folder rather than MATLAB's temporary directory.
%[text] The Phase 2 data provide the true labels and validation windows. The saved H2 prediction vector and network provide the finalized test predictions, class order, and validation-subject accuracy check.
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try   % Live Editor can execute a temporary copy of the script.
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if ~isempty(scriptPath) && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    here = fileparts(scriptPath);
else
    % Fallback for an unsaved Live Editor copy.
    here = "C:\Users\kentm\Documents\GitHub\HumanActivity-DataAnalytics\scripts";
end
[~, folderName] = fileparts(here);
if strcmpi(folderName, "scripts")
    root = fileparts(here);
else
    root = here;
end
res = fullfile(root, "results");
assert(isfile(fullfile(res, "yfitH2.mat")), "results/yfitH2.mat not found. Run p4c_H2 once with evaluateOnTest = true first.");
assert(isfile(fullfile(res, "netH2.mat")),  "results/netH2.mat not found.");
load(fullfile(res, "phase2_data.mat"), "XVal", "YVal", "YTrain", "YTest");
load(fullfile(res, "yfitH2.mat"), "yfitH2");
saved = load(fullfile(res, "netH2.mat"), "net", "classNames");
net = saved.net;
classNames = saved.classNames;

%%
%[text] ## 2. Check the predictions
%[text] Before calculating any metric, confirm that the prediction vector is categorical, has one entry per test window, contains no undefined labels, and uses exactly the same class order as the training labels.
yfit = yfitH2(:);
YTest = YTest(:);
assert(iscategorical(yfit), "yfitH2 must be categorical.");
assert(numel(yfit) == numel(YTest), "yfitH2 and YTest have different lengths.");
assert(isequal(categories(yfit), categories(YTrain)), "Class order of the predictions differs from the training labels.");
assert(isequal(classNames, categories(YTrain)), "Saved network uses a different class order.");
assert(~any(isundefined(yfit)), "yfitH2 contains undefined labels.");
fprintf("Test windows: %d, classes: %d\n", numel(YTest), numel(classNames)); %[output:04b2de6e]

%%
%[text] ## 3. Confusion matrix, precision, recall, and F1 for each class
%[text] With C = confusionmat(YTest, yfit), row = true class and column = predicted class. TP is the diagonal, FP is the column sum minus TP, and FN is the row sum minus TP.
%[text] Precision measures how often predictions of a class are correct. Recall measures how many true windows of that class are recovered. F1 is the harmonic mean of precision and recall, so it is low when either component is low.
[C, order] = confusionmat(YTest, yfit, Order=classNames);
assert(sum(C, "all") == numel(YTest), "Confusion matrix does not count every test window.");
TP = diag(C);
FP = sum(C, 1)' - TP;
FN = sum(C, 2)  - TP;
precision = TP ./ (TP + FP);                 % equation (2)
recall    = TP ./ (TP + FN);                 % equation (3)
f1        = 2 * precision .* recall ./ (precision + recall);   % equation (4)
f1((precision + recall) == 0) = 0;           % a class that is never right has F1 = 0
precision(isnan(precision)) = 0;             % a class that is never predicted has precision 0
perClass = table(string(order), TP, FP, FN, precision, recall, f1, ...
    VariableNames=["Activity" "TP" "FP" "FN" "Precision" "Recall" "F1"]);
disp(perClass); %[output:3fe5105e]

%%
%[text] ## 4. Macro averages (unweighted mean over the six classes) and accuracy
%[text] Macro precision, macro recall, and macro F1 give every activity equal weight by averaging the six class-level values. Test accuracy is the proportion of all test windows classified correctly.
macroPrecision = mean(precision);
macroRecall    = mean(recall);
macroF1        = mean(f1);
testAcc        = sum(TP) / sum(C, "all");
assert(abs(testAcc - mean(yfit == YTest)) < 1e-12, "Accuracy from the matrix disagrees with the direct count.");
fprintf("Test accuracy: %.2f%%nMacro precision: %.4f\nMacro recall: %.4f\nMacro F1: %.4f\n", ... %[output:group:44d73f12] %[output:081819d2]
        100*testAcc, macroPrecision, macroRecall, macroF1); %[output:group:44d73f12] %[output:081819d2]

%%
%[text] ## 5. Validation-subject accuracy (Table 10, third column)
%[text] The validation subjects were never used to train, and this check does not touch the test set. It reuses the same sequence-shape test as `p4c_H2`.
%[text] The validation-subject accuracy is the model-selection measure required by the handout. The code supports MATLAB releases that expect either 128-by-9 or 9-by-128 sequence orientation, while keeping the saved raw data unchanged.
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
valAcc = mean(yVal(:) == YVal(:));
fprintf("Validation-subject accuracy: %.2f%%n", 100*valAcc); %[output:7814543c]

% Cross-check against the last row of the settings log (the run that saved this network)
logFile = fullfile(res, "settings_log_H2.csv");
if isfile(logFile) %[output:group:9f377d3a]
    L = readtable(logFile);
    if abs(L.ValidationSubjectAccuracy(end) - valAcc) > 1e-3
        warning("Validation accuracy (%.4f) differs from the last settings-log row (%.4f). Check which run saved netH2.mat.", ...
                valAcc, L.ValidationSubjectAccuracy(end));
    else
        disp("Validation accuracy matches the last row of settings_log_H2.csv."); %[output:24181789]
    end
end %[output:group:9f377d3a]

%%
%[text] ## 6. The H2 row of Table 10
%[text] The app cross-validation column is not applicable to H2, because the network is trained with `trainnet`, not the Classification Learner app. It is left as NaN.
%[text] The completed row is written to `metrics_H2.csv`. The per-class precision, recall, F1, and confusion-count values are written to `per_class_metrics_H2.csv` for the report and the Project Lead's integrated metrics table.
metricsH2 = table("H2: LSTM", NaN, valAcc, testAcc, macroRecall, macroF1, ...
    VariableNames=["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);
disp(metricsH2); %[output:11a72410]
writetable(metricsH2, fullfile(res, "metrics_H2.csv"));
writetable(perClass,  fullfile(res, "per_class_metrics_H2.csv"));
disp("Saved results/metrics_H2.csv and results/per_class_metrics_H2.csv. Send the first file to the Project Lead."); %[output:3e249b2a]

%%
%[text] ## 7. Weakest classes (a note for the written discussion)
%[text] The final section identifies the two activities with the lowest F1 scores and the most frequent directional confusion. These observations support the Phase 5 discussion of which activities are physically similar and difficult to distinguish.
[~, worst] = sort(f1);
fprintf("Lowest F1: %s (%.3f), then %s (%.3f)\n", string(order(worst(1))), f1(worst(1)), string(order(worst(2))), f1(worst(2))); %[output:4651ae40]
E = C - diag(diag(C));
[nWrong, k] = max(E, [], "all", "linear");
[i, j] = ind2sub(size(E), k);
fprintf("Most common confusion: %s predicted as %s (%d windows)\n", string(order(i)), string(order(j)), nWrong); %[output:921d40b5]

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
%[output:04b2de6e]
%   data: {"dataType":"text","outputData":{"text":"Test windows: 2947, classes: 6\n","truncated":false}}
%---
%[output:3fe5105e]
%   data: {"dataType":"text","outputData":{"text":"          <strong>Activity<\/strong>          <strong>TP<\/strong>     <strong>FP<\/strong>     <strong>FN<\/strong>     <strong>Precision<\/strong>    <strong>Recall<\/strong>       <strong>F1<\/strong>   \n    <strong>____________________<\/strong>    <strong>___<\/strong>    <strong>___<\/strong>    <strong>___<\/strong>    <strong>_________<\/strong>    <strong>_______<\/strong>    <strong>_______<\/strong>\n\n    \"walking\"               456      8     40     0.98276     0.91935       0.95\n    \"walking upstairs\"      451     36     20     0.92608     0.95754    0.94154\n    \"walking downstairs\"    415     47      5     0.89827      0.9881    0.94104\n    \"sitting\"               303     28    188     0.91541     0.61711    0.73723\n    \"standing\"              504    180     28     0.73684     0.94737    0.82895\n    \"laying\"                519      0     18           1     0.96648    0.98295\n\n","truncated":false}}
%---
%[output:081819d2]
%   data: {"dataType":"text","outputData":{"text":"Test accuracy: 89.85%nMacro precision: 0.9099\nMacro recall: 0.8993\nMacro F1: 0.8970\n","truncated":false}}
%---
%[output:7814543c]
%   data: {"dataType":"text","outputData":{"text":"Validation-subject accuracy: 96.62%n","truncated":false}}
%---
%[output:24181789]
%   data: {"dataType":"text","outputData":{"text":"Validation accuracy matches the last row of settings_log_H2.csv.\n","truncated":false}}
%---
%[output:11a72410]
%   data: {"dataType":"text","outputData":{"text":"      <strong>Model<\/strong>       <strong>AppCrossValidationAccuracy<\/strong>    <strong>ValidationSubjectAccuracy<\/strong>    <strong>TestAccuracy<\/strong>    <strong>MacroRecall<\/strong>    <strong>MacroF1<\/strong>\n    <strong>__________<\/strong>    <strong>__________________________<\/strong>    <strong>_________________________<\/strong>    <strong>____________<\/strong>    <strong>___________<\/strong>    <strong>_______<\/strong>\n\n    \"H2: LSTM\"               NaN                         0.96623               0.89854         0.89932      0.89695\n\n","truncated":false}}
%---
%[output:3e249b2a]
%   data: {"dataType":"text","outputData":{"text":"Saved results\/metrics_H2.csv and results\/per_class_metrics_H2.csv. Send the first file to the Project Lead.\n","truncated":false}}
%---
%[output:4651ae40]
%   data: {"dataType":"text","outputData":{"text":"Lowest F1: sitting (0.737), then standing (0.829)\n","truncated":false}}
%---
%[output:921d40b5]
%   data: {"dataType":"text","outputData":{"text":"Most common confusion: sitting predicted as standing (180 windows)\n","truncated":false}}
%---
