%[text] # CpE-IPC 311 Final Project - Phase 4c: Model H2 (LSTM)
%[text] Owner: Role 5 (Deep Learning Modeler). Reviewer: Role 2 (Data Engineer).
%[text] Requires results/phase2\_data.mat and results/split.mat from Phase 2, and the Deep Learning Toolbox.
%[text] Produces: results/netH2.mat (do not submit), results/yfitH2.mat, results/settings\_log\_H2.csv, results/metrics\_H2.csv, results/H2\_training\_progress.png, results/H2\_confusion.png
%[text] Workflow: tune the settings in section 3 using validation accuracy only. When all three models are fixed, set `evaluateOnTest = true` in section 11 and run once.
rng(311);                                   % persistent rule: repeatable randomness

%%
%[text] ## 1. Locate the project and load the Phase 2 data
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
res = fullfile(root, "results");
assert(isfile(fullfile(res, "phase2_data.mat")), "Run Phase 2 first: results/phase2_data.mat not found.");
assert(isfile(fullfile(res, "split.mat")),       "Run Phase 2 first: results/split.mat not found.");
load(fullfile(res, "phase2_data.mat"), "XTrain", "XVal", "XTest", "YTrain", "YVal", "YTest", ...
     "subjTrain", "subjVal", "subjTest");
load(fullfile(res, "split.mat"), "trainSubjects", "valSubjects", "testSubjects");

%%
%[text] ## 2. Check the inputs (the same subject split as every other model)
assert(all(ismember(subjTrain, trainSubjects)) && all(ismember(subjVal, valSubjects)) && ...
       all(ismember(subjTest, testSubjects)), "Windows do not follow results/split.mat.");
assert(isempty(intersect(subjTrain, subjVal)) && isempty(intersect(subjTrain, subjTest)) && ...
       isempty(intersect(subjVal, subjTest)), "A subject appears in more than one set.");
for c = {XTrain, XVal, XTest}
    assert(iscell(c{1}) && iscolumn(c{1}) && isequal(size(c{1}{1}), [128 9]), ...
           "Sequences must be 128 time steps by 9 channels.");
end
assert(numel(XTrain) == numel(YTrain) && numel(XVal) == numel(YVal) && numel(XTest) == numel(YTest), ...
       "Sequences and labels are misaligned.");
classNames = categories(YTrain);
assert(isequal(classNames, categories(YVal)) && isequal(classNames, categories(YTest)), ...
       "Class order differs between sets.");
assert(numel(classNames) == 6, "Expected 6 activity classes.");
fprintf("Windows - training: %d, validation: %d, test: %d\n", numel(XTrain), numel(XVal), numel(XTest)); %[output:8ba8f8cd]
disp(classNames'); %[output:2fe66431]

%%
%[text] ## 3. Settings (edit here, one change at a time, and describe it in runNote)
%[text] Starting values come from Table 9 of the project handout. If time runs short, the handout allows numHiddenUnits = 32 and maxEpochs = 15.
runNote        = "Starting values from handout";
numHiddenUnits = 100;
dropoutRate    = 0.2;
initialLR      = 1e-3;
miniBatchSize  = 64;
maxEpochs      = 30;
valFrequency   = 50;

%%
%[text] ## 4. Define the network
layers = [
    sequenceInputLayer(9, Normalization="zscore")
    lstmLayer(numHiddenUnits, OutputMode="last")
    dropoutLayer(dropoutRate)
    fullyConnectedLayer(numel(classNames))
    softmaxLayer];
net = dlnetwork(layers);

%%
%[text] ## 5. Check how this MATLAB release reads the sequence shape
%[text] The handout stores each window as 128 x 9 (time steps by channels). This test tries it on the untrained network. If this release expects channels first, it uses the transposed 9 x 128 form for training only. The saved data stay 128 x 9.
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
if transposeSeq %[output:group:0010402f]
    prep = @(S) cellfun(@transpose, S, UniformOutput=false);
    disp("This release reads sequences as channels x time steps: using the transposed form for training.");
else
    prep = @(S) S;
    disp("Sequences are read as 128 x 9: no change needed."); %[output:2381e4c0]
end %[output:group:0010402f]
XTrainIn = prep(XTrain);  XValIn = prep(XVal);  XTestIn = prep(XTest);

%%
%[text] ## 6. Train the network (validation subjects only)
options = trainingOptions("adam", ...
    InitialLearnRate=initialLR, MiniBatchSize=miniBatchSize, MaxEpochs=maxEpochs, ...
    Shuffle="every-epoch", ...
    ValidationData={XValIn, YVal}, ValidationFrequency=valFrequency, ...
    OutputNetwork="best-validation", Metrics="accuracy", ...
    ExecutionEnvironment="cpu", ...   % CPU gives the most repeatable numbers
    Plots="training-progress", Verbose=false);
[net, info] = trainnet(XTrainIn, YTrain, net, "crossentropy", options);

%%
%[text] ## 7. Training-progress plot (for the report)
%[text] If training accuracy keeps rising while validation accuracy stays flat or falls, the network is overfitting. Reduce `maxEpochs` or `numHiddenUnits` in section 3 and log the change.
try
    figure;
    tl = tiledlayout(2, 1);
    nexttile; plot(info.TrainingHistory.Iteration, info.TrainingHistory.Loss); hold on
    plot(info.ValidationHistory.Iteration, info.ValidationHistory.Loss, "o-");
    xlabel("Iteration"); ylabel("Loss"); legend("Training", "Validation"); grid on
    nexttile; plot(info.TrainingHistory.Iteration, info.TrainingHistory.Accuracy); hold on
    plot(info.ValidationHistory.Iteration, info.ValidationHistory.Accuracy, "o-");
    xlabel("Iteration"); ylabel("Accuracy (%)"); legend("Training", "Validation"); grid on
    title(tl, "Model H2 (LSTM): training progress");
    exportgraphics(gcf, fullfile(res, "H2_training_progress.png"));
catch plotErr
    warning("Could not draw the plot (%s). Take a screenshot of the training window instead.", plotErr.message);
end

%%
%[text] ## 8. Validation-subject accuracy (used to choose settings)
scoresVal = minibatchpredict(net, XValIn);
yVal = scores2label(scoresVal, classNames);
valAcc = mean(yVal == YVal);
try
    trainAcc = info.TrainingHistory.Accuracy(end) / 100;
catch
    trainAcc = NaN;
end
fprintf("Validation-subject accuracy: %.2f%%n", 100*valAcc);

%%
%[text] ## 9. Settings log (one row per run)
runTime = string(datetime("now", Format="yyyy-MM-dd HH:mm"));
logRow = table(runTime, string(runNote), "LSTM", numHiddenUnits, dropoutRate, initialLR, miniBatchSize, ...
    maxEpochs, valFrequency, trainAcc, valAcc, ...
    VariableNames=["Time" "Note" "Type" "HiddenUnits" "Dropout" "InitialLearnRate" "MiniBatchSize" ...
                   "MaxEpochs" "ValidationFrequency" "FinalTrainAccuracy" "ValidationSubjectAccuracy"]);
logFile = fullfile(res, "settings_log_H2.csv");
writetable(logRow, logFile, WriteMode="append", WriteVariableNames=~isfile(logFile));
disp(readtable(logFile));

%%
%[text] ## 10. Save the network (do not submit this file)
save(fullfile(res, "netH2.mat"), "net", "classNames");

%%
%[text] ## 11. Test the final model ONCE
%[text] Leave `evaluateOnTest = false` while tuning. Set it to true only after the settings of all three models are fixed.
evaluateOnTest = false;
allowSecondTestRun = false;   % keep false: the test set is used once per model
yfitFile = fullfile(res, "yfitH2.mat");
if evaluateOnTest
    if isfile(yfitFile) && ~allowSecondTestRun
        error("results/yfitH2.mat already exists. The test set is used once per model.");
    end
    scores = minibatchpredict(net, XTestIn);               % numWindows x 6 class scores
    yfitH2 = scores2label(scores, classNames);
    yfitH2 = yfitH2(:);
    assert(isequal(categories(yfitH2), categories(YTrain)), "Class order of predictions differs from training labels.");
    assert(numel(yfitH2) == numel(YTest), "Prediction count differs from the test set.");
    save(yfitFile, "yfitH2");

    % Metrics (Table 10)
    [C, order] = confusionmat(YTest, yfitH2, Order=classNames);
    precision = diag(C) ./ sum(C, 1)';
    recall    = diag(C) ./ sum(C, 2);
    f1        = 2 * precision .* recall ./ (precision + recall);
    testAcc   = mean(yfitH2 == YTest);
    perClass  = table(string(order), precision, recall, f1, VariableNames=["Activity" "Precision" "Recall" "F1"]);
    disp(perClass);
    metricsH2 = table("H2: LSTM", NaN, valAcc, testAcc, mean(recall, "omitnan"), mean(f1, "omitnan"), ...
        VariableNames=["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);
    disp(metricsH2);
    writetable(metricsH2, fullfile(res, "metrics_H2.csv"));
    writetable(perClass, fullfile(res, "per_class_metrics_H2.csv"));

    figure;
    confusionchart(YTest, yfitH2, Title="Model H2 (LSTM): test-set confusion matrix", ...
                   RowSummary="row-normalized", ColumnSummary="column-normalized");
    exportgraphics(gcf, fullfile(res, "H2_confusion.png"));
    disp("Test predictions saved to results/yfitH2.mat. Do not change any settings now.");
else
    disp("Test set not used. Tune with validation accuracy, then set evaluateOnTest = true once.");
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright","rightPanelPercent":28.9}
%---
%[output:8ba8f8cd]
%   data: {"dataType":"text","outputData":{"text":"Windows - training: 5990, validation: 1362, test: 2947\n","truncated":false}}
%---
%[output:2fe66431]
%   data: {"dataType":"text","outputData":{"text":"    {'walking'}    {'walking upstairs'}    {'walking downstairs'}    {'sitting'}    {'standing'}    {'laying'}\n\n","truncated":false}}
%---
%[output:2381e4c0]
%   data: {"dataType":"text","outputData":{"text":"Sequences are read as 128 x 9: no change needed.\n","truncated":false}}
%---
