%[text] # CpE-IPC 311 Final Project - Phase 4c: Model H2 (LSTM)
%[text] Owner: Role 5 (Deep Learning Modeler). Reviewer: Role 2 (Data Engineer).  
%[text] Requires `results/phase2_data.mat` and `results/split.mat` from Phase 2, and the Deep Learning Toolbox.  
%[text] Produces: `results/netH2.mat` (do not submit), `results/yfitH2.mat`, `results/settings_log_H2.csv`,  
%[text] `results/metrics_H2.csv`, `results/H2_training_progress.png`, `results/H2_confusion.png`  
%[text] Workflow: tune the settings in section 3 using validation accuracy only. When all three models are  
%[text] fixed, set `evaluateOnTest` = true in section 3 and run once. In that mode the script LOADS the saved  
%[text] network (it does not retrain), so the test result belongs to the network you selected.
rng(311); % persistent rule: repeatable randomness

%%
%[text] ## 1. Locate the project and load the Phase 2 data
scriptPath = mfilename("fullpath");
if ~isempty(scriptPath)
    here = fileparts(scriptPath);
else
    try % Live Editor fallback when mfilename is empty.
        here = fileparts(matlab.desktop.editor.getActiveFilename);
    catch
        here = '';
    end
end
if isempty(here), here = pwd; end
[~, folderName] = fileparts(here);
if strcmpi(folderName, "scripts")
    root = fileparts(here);
else
    root = here;
end
res = fullfile(root, "results");
sourceRes = res;
assert(isfile(fullfile(sourceRes, "phase2_data.mat")), "Run Phase 2 first: results/phase2_data.mat not found.");
assert(isfile(fullfile(sourceRes, "split.mat")), "Run Phase 2 first: results/split.mat not found.");
load(fullfile(sourceRes, "phase2_data.mat"), "XTrain", "XVal", "XTest", "YTrain", "YVal", "YTest", ...
    "subjTrain", "subjVal", "subjTest");
load(fullfile(sourceRes, "split.mat"), "trainSubjects", "valSubjects", "testSubjects");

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
fprintf("Windows - training: %d, validation: %d, test: %d\n", numel(XTrain), numel(XVal), numel(XTest));
disp(classNames');

%%
%[text] ## 3. Settings (edit here, one change at a time, and describe it in runNote)
%[text] Starting values come from Table 9 of the project handout. If time runs short, the handout allows `numHiddenUnits` = 32 and `maxEpochs` = 15.
runNote = "Starting values from handout";
numHiddenUnits = 100;
dropoutRate = 0.2;
initialLR = 1e-3;
miniBatchSize = 64;
maxEpochs = 30;
valFrequency = 50;

% Run mode (moved here so that training and testing are separate runs).
% false = tune: train, plot, log, save the network, never touch the test set.
% true  = final: load the saved network, predict the test set ONCE, compute the metrics.
evaluateOnTest = false; % Set true once after all settings are fixed.
allowSecondTestRun = false; % keep false: the test set is used once per model
yfitFile = fullfile(res, "yfitH2.mat");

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
%[text] The handout stores each window as 128 x 9 (time steps by channels). This test tries it on the untrained network. If this release expects channels first, it uses the transposed 9 x 128 form for training only. The saved data stay 128 x 9. (Probed with training windows only.)
transposeSeq = false;
try
    minibatchpredict(net, XTrain(1:2));
catch firstErr
    try
        minibatchpredict(net, cellfun(@transpose, XTrain(1:2), UniformOutput=false));
        transposeSeq = true;
    catch
        rethrow(firstErr);
    end
end
if transposeSeq
    prep = @(S) cellfun(@transpose, S, UniformOutput=false);
    disp("This release reads sequences as channels x time steps: using the transposed form for training.");
else
    prep = @(S) S;
    disp("Sequences are read as 128 x 9: no change needed.");
end
XTrainIn = prep(XTrain); XValIn = prep(XVal); XTestIn = prep(XTest);

%%
%[text] ## 6. Train the network (validation subjects only) - or load it in final mode
if evaluateOnTest
    netFile = fullfile(res, "netH2.mat");
    assert(isfile(netFile), "results/netH2.mat not found. Run once with evaluateOnTest = false first.");
    saved = load(netFile, "net", "classNames");
    assert(isequal(saved.classNames, classNames), "Saved network has a different class order.");
    net = saved.net;
    info = [];
    disp("Final mode: loaded the saved network from results/netH2.mat (no retraining).");
else
    if isfile(yfitFile) && ~allowSecondTestRun
        error("results/yfitH2.mat exists: the test set was already used. Do not retrain or change settings now.");
    end
    % Use programmatic plotting below so the script also runs headlessly.
    options = trainingOptions("adam", ...
        InitialLearnRate=initialLR, MiniBatchSize=miniBatchSize, MaxEpochs=maxEpochs, ...
        Shuffle="every-epoch", ...
        ValidationData={XValIn, YVal}, ValidationFrequency=valFrequency, ...
        OutputNetwork="best-validation", Metrics="accuracy", ...
        ExecutionEnvironment="cpu", ... % CPU gives the most repeatable numbers
        Plots="none", Verbose=false);
    tStart = tic;
    [net, info] = trainnet(XTrainIn, YTrain, net, "crossentropy", options);
    fprintf("Training time: %.1f s\n", toc(tStart));
    % Save immediately so a graphics failure cannot discard the trained model.
    save(fullfile(res, "netH2.mat"), "net", "classNames", "info");
end

%%
%[text] ## 7. Training-progress plot (for the report)
%[text] If training accuracy keeps rising while validation accuracy stays flat or falls, the network is overfitting. Reduce `maxEpochs` or `numHiddenUnits` in section 3 and log the change.
if ~evaluateOnTest && usejava("desktop")
    try
        figure;
        tl = tiledlayout(2, 1);
        nexttile; plot(info.TrainingHistory.Iteration, info.TrainingHistory.Loss); hold on
        plot(info.ValidationHistory.Iteration, info.ValidationHistory.Loss, "o-");
        xlabel("Iteration"); ylabel("Loss"); legend("Training", "Validation"); grid on
        nexttile; plot(info.TrainingHistory.Iteration, info.TrainingHistory.Accuracy); hold on
        plot(info.ValidationHistory.Iteration, info.ValidationHistory.Accuracy, "o-");
        try % mark the iteration of the returned (best-validation) network
            xline(info.OutputNetworkIteration, "--k", "Selected network", HandleVisibility="off");
        catch
        end
        xlabel("Iteration"); ylabel("Accuracy (%)"); legend("Training", "Validation"); grid on
        title(tl, "Model H2 (LSTM): training progress");
        exportgraphics(gcf, fullfile(res, "H2_training_progress.png"));
    catch plotErr
        warning("Could not draw the plot (%s). Take a screenshot of the training window instead.", plotErr.message);
    end
end

%%
%[text] ## 8. Validation-subject accuracy (used to choose settings)
scoresVal = minibatchpredict(net, XValIn);
yVal = scores2label(scoresVal, classNames);
valAcc = mean(yVal(:) == YVal(:));
trainAcc = NaN;
if ~evaluateOnTest
    % Accuracy of the SELECTED network on all training windows (the last mini-batch value is noisy
    % and belongs to the last iteration, not to the best-validation network).
    try
        yTr = scores2label(minibatchpredict(net, XTrainIn), classNames);
        trainAcc = mean(yTr(:) == YTrain(:));
    catch
        trainAcc = NaN;
    end
    fprintf("Training accuracy: %.2f%%\n", 100*trainAcc);
end
fprintf("Validation-subject accuracy: %.2f%%\n", 100*valAcc);

%%
%[text] ## 9. Settings log (one row per run)
%[text] Keep these 11 columns unchanged: appending rows with different columns to an existing CSV fails.
if ~evaluateOnTest
    runTime = string(datetime("now", Format="yyyy-MM-dd HH:mm"));
    logRow = table(runTime, string(runNote), "LSTM", numHiddenUnits, dropoutRate, initialLR, miniBatchSize, ...
        maxEpochs, valFrequency, trainAcc, valAcc, ...
        VariableNames=["Time" "Note" "Type" "HiddenUnits" "Dropout" "InitialLearnRate" "MiniBatchSize" ...
        "MaxEpochs" "ValidationFrequency" "FinalTrainAccuracy" "ValidationSubjectAccuracy"]);
    logFile = fullfile(res, "settings_log_H2.csv");
    writetable(logRow, logFile, WriteMode="append", WriteVariableNames=~isfile(logFile));
    disp(readtable(logFile));
end

%%
%[text] ## 10. Save the network (do not submit this file)
if ~evaluateOnTest
    save(fullfile(res, "netH2.mat"), "net", "classNames", "info");
end

%%
%[text] ## 11. Test the final model ONCE
%[text] Leave `evaluateOnTest` = false (section 3) while tuning. Set it to true only after the settings of all three models are fixed. The saved network is loaded in section 6; nothing is retrained.
if evaluateOnTest
    scores = minibatchpredict(net, XTestIn); % numWindows x 6 class scores
    yfitH2 = scores2label(scores, classNames);
    yfitH2 = yfitH2(:);
    assert(isequal(categories(yfitH2), categories(YTrain)), "Class order of predictions differs from training labels.");
    assert(numel(yfitH2) == numel(YTest), "Prediction count differs from the test set.");

    if isfile(yfitFile) && ~allowSecondTestRun
        % Fresh-session rerun: do not overwrite, prove the saved predictions are reproduced.
        old = load(yfitFile, "yfitH2");
        assert(isequal(old.yfitH2, yfitH2), "Rerun does not reproduce the saved results/yfitH2.mat.");
        disp("Rerun reproduces the saved test predictions exactly.");
    else
        save(yfitFile, "yfitH2");
    end

    % Metrics (Table 10)
    [C, order] = confusionmat(YTest, yfitH2, Order=classNames);
    precision = diag(C) ./ sum(C, 1)';
    recall = diag(C) ./ sum(C, 2);
    f1 = 2 * precision .* recall ./ (precision + recall);
    testAcc = mean(yfitH2 == YTest);
    perClass = table(string(order), precision, recall, f1, VariableNames=["Activity" "Precision" "Recall" "F1"]);
    disp(perClass);
    metricsH2 = table("H2: LSTM", NaN, valAcc, testAcc, mean(recall, "omitnan"), mean(f1, "omitnan"), ...
        VariableNames=["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);
    disp(metricsH2);
    writetable(metricsH2, fullfile(res, "metrics_H2.csv"));
    writetable(perClass, fullfile(res, "per_class_metrics_H2.csv"));

    if usejava("desktop")
        figure;
        confusionchart(YTest, yfitH2, Title="Model H2 (LSTM): test-set confusion matrix", ...
            RowSummary="row-normalized", ColumnSummary="column-normalized");
        exportgraphics(gcf, fullfile(res, "H2_confusion.png"));
    else
        writematrix(C, fullfile(res, "H2_confusion_matrix.csv"));
    end
    disp("Test predictions saved to results/yfitH2.mat. Do not change any settings now.");
else
    disp("Test set not used. Tune with validation accuracy, then set evaluateOnTest = true once.");
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline"}
%---
