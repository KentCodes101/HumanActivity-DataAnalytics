%[text] # CpE-IPC 311 Final Project - Phase 4c: Model H2 (LSTM)
%[text] Owner: Role 5 (Deep Learning Modeler). Reviewer: Role 2 (Data Engineer).  
%[text] Requires `results/phase2_data.mat` and `results/split.mat` from Phase 2, and the Deep Learning Toolbox.  
%[text] Produces: `results/netH2.mat` (do not submit), `results/yfitH2.mat`, `results/settings_log_H2.csv`,  
%[text] `results/metrics_H2.csv`, `results/H2_training_progress.png`, `results/H2_confusion.png` 
%[text] Workflow: tune the settings in section 3 using validation accuracy only. When all three models are  
%[text] fixed, set `evaluateOnTest` = true in section 3 and run once. In that mode the script LOADS the saved  
%[text] 
%[text] open('scripts/p5\_step1\_H2.mlx')network (it does not retrain), so the test result belongs to the network you selected.
rng(311); % persistent rule: repeatable randomness

%%
%[text] ## 1. Locate the project and load the Phase 2 data
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try % Live Editor fallback when mfilename is empty.
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if ~isempty(scriptPath) && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    here = fileparts(scriptPath);
else
    % Known project fallback for an unsaved Live Editor temporary copy.
    here = pwd;   % portable fallback: walk up to the folder that holds results/
    while ~isfolder(fullfile(here, "results")) && ~strcmp(here, fileparts(here)), here = fileparts(here); end
    here = fullfile(here, "scripts");
end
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
fprintf("Windows - training: %d, validation: %d, test: %d\n", numel(XTrain), numel(XVal), numel(XTest)); %[output:58ee62f0]
disp(classNames'); %[output:174b2fff]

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

% If the final test predictions already exist, never start a new training run.
% Switch automatically to final/reproducibility mode so the script can be
% rerun safely and Phase 5 can use the saved H2 outputs.
if ~evaluateOnTest && isfile(yfitFile) && ~allowSecondTestRun %[output:group:9bbf38e2]
    evaluateOnTest = true;
    disp("Existing results/yfitH2.mat found; loading the saved network instead of retraining."); %[output:31d3fb3d]
end %[output:group:9bbf38e2]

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
if transposeSeq %[output:group:92c9b25e]
    prep = @(S) cellfun(@transpose, S, UniformOutput=false);
    disp("This release reads sequences as channels x time steps: using the transposed form for training.");
else
    prep = @(S) S;
    disp("Sequences are read as 128 x 9: no change needed."); %[output:9a594f15]
end %[output:group:92c9b25e]
XTrainIn = prep(XTrain); XValIn = prep(XVal); XTestIn = prep(XTest);

%%
%[text] ## 6. Train the network (validation subjects only) - or load it in final mode
if evaluateOnTest %[output:group:0110ad06]
    netFile = fullfile(res, "netH2.mat");
    assert(isfile(netFile), "results/netH2.mat not found. Run once with evaluateOnTest = false first.");
    saved = load(netFile, "net", "classNames");
    assert(isequal(saved.classNames, classNames), "Saved network has a different class order.");
    net = saved.net;
    info = [];
    disp("Final mode: loaded the saved network from results/netH2.mat (no retraining)."); %[output:4f28bde0]
else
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
end %[output:group:0110ad06]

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
    fprintf("Training accuracy: %.2f%%n", 100*trainAcc);
end
fprintf("Validation-subject accuracy: %.2f%%n", 100*valAcc); %[output:5b6f7bc1]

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
if evaluateOnTest %[output:group:7a6192b1]
    scores = minibatchpredict(net, XTestIn); % numWindows x 6 class scores
    yfitH2 = scores2label(scores, classNames);
    yfitH2 = yfitH2(:);
    assert(isequal(categories(yfitH2), categories(YTrain)), "Class order of predictions differs from training labels.");
    assert(numel(yfitH2) == numel(YTest), "Prediction count differs from the test set.");

    if isfile(yfitFile) && ~allowSecondTestRun
        % Fresh-session rerun: do not overwrite, prove the saved predictions are reproduced.
        old = load(yfitFile, "yfitH2");
        assert(isequal(old.yfitH2, yfitH2), "Rerun does not reproduce the saved results/yfitH2.mat.");
        disp("Rerun reproduces the saved test predictions exactly."); %[output:955bbaef]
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
    disp(perClass); %[output:6584b291]
    metricsH2 = table("H2: LSTM", NaN, valAcc, testAcc, mean(recall, "omitnan"), mean(f1, "omitnan"), ...
        VariableNames=["Model" "AppCrossValidationAccuracy" "ValidationSubjectAccuracy" "TestAccuracy" "MacroRecall" "MacroF1"]);
    disp(metricsH2); %[output:1f4b7cae]
    writetable(metricsH2, fullfile(res, "metrics_H2.csv"));
    writetable(perClass, fullfile(res, "per_class_metrics_H2.csv"));

    if usejava("desktop")
        figure; %[output:9d7fefa3]
        confusionchart(YTest, yfitH2, Title="Model H2 (LSTM): test-set confusion matrix", ... %[output:9d7fefa3]
            RowSummary="row-normalized", ColumnSummary="column-normalized"); %[output:9d7fefa3]
        exportgraphics(gcf, fullfile(res, "H2_confusion.png")); %[output:9d7fefa3]
    else
        writematrix(C, fullfile(res, "H2_confusion_matrix.csv"));
    end
    disp("Test predictions saved to results/yfitH2.mat. Do not change any settings now."); %[output:63f70285]
else
    disp("Test set not used. Tune with validation accuracy, then set evaluateOnTest = true once.");
end %[output:group:7a6192b1]

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
%[output:58ee62f0]
%   data: {"dataType":"text","outputData":{"text":"Windows - training: 5990, validation: 1362, test: 2947\n","truncated":false}}
%---
%[output:174b2fff]
%   data: {"dataType":"text","outputData":{"text":"    {'walking'}    {'walking upstairs'}    {'walking downstairs'}    {'sitting'}    {'standing'}    {'laying'}\n\n","truncated":false}}
%---
%[output:31d3fb3d]
%   data: {"dataType":"text","outputData":{"text":"Existing results\/yfitH2.mat found; loading the saved network instead of retraining.\n","truncated":false}}
%---
%[output:9a594f15]
%   data: {"dataType":"text","outputData":{"text":"Sequences are read as 128 x 9: no change needed.\n","truncated":false}}
%---
%[output:4f28bde0]
%   data: {"dataType":"text","outputData":{"text":"Final mode: loaded the saved network from results\/netH2.mat (no retraining).\n","truncated":false}}
%---
%[output:5b6f7bc1]
%   data: {"dataType":"text","outputData":{"text":"Validation-subject accuracy: 96.62%n","truncated":false}}
%---
%[output:955bbaef]
%   data: {"dataType":"text","outputData":{"text":"Rerun reproduces the saved test predictions exactly.\n","truncated":false}}
%---
%[output:6584b291]
%   data: {"dataType":"text","outputData":{"text":"          <strong>Activity<\/strong>          <strong>Precision<\/strong>    <strong>Recall<\/strong>       <strong>F1<\/strong>   \n    <strong>____________________<\/strong>    <strong>_________<\/strong>    <strong>_______<\/strong>    <strong>_______<\/strong>\n\n    \"walking\"                0.98276     0.91935       0.95\n    \"walking upstairs\"       0.92608     0.95754    0.94154\n    \"walking downstairs\"     0.89827      0.9881    0.94104\n    \"sitting\"                0.91541     0.61711    0.73723\n    \"standing\"               0.73684     0.94737    0.82895\n    \"laying\"                       1     0.96648    0.98295\n\n","truncated":false}}
%---
%[output:1f4b7cae]
%   data: {"dataType":"text","outputData":{"text":"      <strong>Model<\/strong>       <strong>AppCrossValidationAccuracy<\/strong>    <strong>ValidationSubjectAccuracy<\/strong>    <strong>TestAccuracy<\/strong>    <strong>MacroRecall<\/strong>    <strong>MacroF1<\/strong>\n    <strong>__________<\/strong>    <strong>__________________________<\/strong>    <strong>_________________________<\/strong>    <strong>____________<\/strong>    <strong>___________<\/strong>    <strong>_______<\/strong>\n\n    \"H2: LSTM\"               NaN                         0.96623               0.89854         0.89932      0.89695\n\n","truncated":false}}
%---
%[output:9d7fefa3]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAAZwAAAD3CAYAAAApBeIUAAAQAElEQVR4AeydB4BURdLHawkLkpNkCZ5iToAkFTCeChIEFP309AygYgBFROEUFVAxsJJUMIDeYULJinoioJJFUZGgknOQtKQlfe\/X0Htv387szuzOm52ZLbSmX3dXp3qz\/e+qru4pUK5cuaNKKgP9Duh3QL8D+h3w+ztQQPSfSkAloBJQCagEoiABBZwoCFmbiFMJaLdVAiqBiEpAASei4tTKVAIqAZWASiCYBBRwgklG01UCKgGVgEogmARylK6AkyOxaSGVgEpAJaASCFcCCjjhSiwC\/A0bNpSvvvpKZs2aZeiTTz6R2rVrZ6j5+eefN3mW54EHHsiQn5PIDTfcINOnTzfEcyh1uPuaVR9sfxkXZdx1EyedsbjrsGVIh+CB11020DN1wE958m081PLIGplTh6VRo0ZRVTohn+mOrGx+sHDixIlZvifGQ79sedqlfdqjftpJbzTMB8ZPPWEWC5nd7\/oDdYR3aWUUKD8v0+ibfY+EkZY99flRb17KjLb5vvNOkZ8CDhLJY6pQoYJceOGF6b3gBZ166qnp8UR84I+rWbNmGYZWokQJ6du3rzBJZ8hwRZBN8+bNJS0tTRYsWODKyfrR5lL38OHDpWrVqjbJhHXq1BH+KKjfJOTwo379+hlKNmjQQBhXhkQnMn\/+fElOTpYbb7wx02LDyc72\/0Dyy7ZQGAx+1x+oKwDczTffHCgrz9P43rRq1SpDPzZs2JAhrpHMEkBu7r83BZzMMop6ChNP3bp109sFfACh9IQEe+BLaCd8VvmNGzeWrl27Smpqqpmc27ZtG3TELVu2NGCxdetWmTdvXlC+YBkWAACsgQMHCm2PHj3asNMn6ify0UcfCYBIPkQ\/SV+\/fr0wKZIGLVq0iOR0og7GZxO8AGTT586da8bLe+Z923QNY18CfF949z179oxoZ2+77TbzfSSMaMUxVJkCTh6\/jO3bt5seVKlSxYR8AD6AEBMwEyNpbsIMwwSI+m0JddXNwzOrVJuPWadSpUokZyJWlpaPkHgmpggmuCd9q6Vs3rxZdu3aZVpxy8IkuD7sBP7777\/LihUrXDmhPVarVs0wItdVq1aZ50mTJglAQsTm8xwOUR\/vi\/dWs2ZNUxTgAYBsnkk8\/jFnzhzTJvwtWrQ4niqC7HkHwbQtNDDy0MgoRAi\/ff+0ybsmDeKZNHgt2TbIt2TLZ1e\/rcMdBvo+8t1z8\/DsbZc46RD8ADzPyIxJ3Z1Pupvor+07IX8P9MPNwzP1km8J2TFG8iCbT+it07ZPekpKilkMUYYFB3IFGAipGx7yIOTtTXenwQ9l1RfqscS4GB9lLLnbs\/nw3HnnnUZTt3z0g7ZtXd6QMc6aNcuU6ekAqC1HXdRLWeqw6fC764AHXptPaHnIGzBgQAa5KeC4pZcHz6tXrzYrXf7IeLn8MVhz2uLFizP1iJfZrVs3Y45xZ\/JHQJ5N4w+IycjGMevAwwRn0wjhs3\/oxCHipPPsBw0ePNis5GgHTYI2KlasKKVKleJRgpkqkA9ygmndunUEYRMABwAgDyYRxglwtWvXzvSJP7qwK3UKUOeff\/5p3gsLBidJLLCijUGkucmOk77w3t15OXn2\/oFTB3XzR08ecb4jyJ1nN7Vv314sjzs9u2fKdOnSxYzbzct3j7ZsGnL2tkucdMsTaki9fJfd\/Hyv6Qf9IZ3vChMl\/SBuie8PJh7ybRohfN466Z97YocvJ0RbmIp5F+7y9KVPnz7upEzPjDWUv3cKIoO77rrLWACIQ7TZo0ePbM229KV169YUMURdd999t\/DdoQ6T6Hyg2VkZEyJzeJ2s9P+RG\/1OT3A9KOC4hJEXjzt27DArXV4qE5SdeFkts4p394kvbr169UzSsmXLzATJF4AVBok88yWAatWqRZJxECCdPya7ijcZzgd\/TPyh0RYmLfgIiVOeehy2sP5nHEzkrHQsESc9q4ruu+8+sxKi7bFjxwZkRXPgy83kvmnTpoA82SUCcPTL8jF+4kxOyNem5yTEvEbfWDAAIFZb4j2S7q3TgiZAy3snH8DjPQCAACFpbiKNPN4\/6YTwo6WxH4R8+D6QBvFMmtWirPZoy9nvheUJVj+LBNrzElozZXlvfHdsm\/DxXUWmoXzP0BboK+X4ntIvZEHcTdRHvaQFGwN5mGX5ziF3azqlf\/STdL5v8LkJrYr+Wz7y0KgZuzsNviuvvFKWLFkCS7bk\/t7avlAHBbP6Ows0Vvpn5cSz92\/Uyo48yxeq2ZY+UY6QviGnlStXmnmGfiNL3rVdUPGdIk47lOOd0T5l+Z7xtwbYIXPSqFcBB0nkMbGBTBf4cgM6vGhenHdStXm8wGHDhlHEEBM0abx8vgwQz6SRBxMTyYcffmg224lDdkKkvZSUFONtRUic8tQDn9\/EKpeJn3YmTJggmJt49tLxyc2MwZrDvDyhxJnI3BMIZRgzY2dyJJ4TWrp0qaDJ8Ad+2WWXCcDDHylaVaD6eL\/kI2smpUA8oaYBWAAX\/KwwAVGIZ9JYwTKBWa0KeZPPChsAY8Jg0oc3HLJjsPIDuPnOUR+TMu8ykt8z5IS8kNvkyZNNV\/luu8cA2CN7MhkjEx\/P9OWHH37g0WgByMNEnA\/+3gBt59F8\/4jzHAniu0p\/6TfaChM0ckNGvB\/bP29bof69u8tNmzYt3dTM94523fnBnpkr2Fckn77ZcnZuYr+U7zb5lvi+MAb+nvgbBlD4ntn8QKECTiCpRDnNvmBeFh5YNG8nBp4t2T9c9jrY87DpPJNm4zYkjTwb94asQrxpuY3zxWUy54toiTjp3rqZGLBjM\/mRxx8iq0me\/SYmHyZE+mhXb7SJ\/OkXz+HSzp07jXmUieWKK64QgIc\/XCaccOsKl99OxNmVY3JAM7B8yJ5JGQpmBoEXmfCu4LNEnIlozJgxsBiywAMP+ZSL5PcslEWHG3ytFmk653x4406S+Z\/vJ8BlIhH+4Ls2YsQIs1Ciar4fAA8yAqDdwEe+pXD\/3vmuMZfY8uGEgeaK7OpjccYYIL5HobSngBOKlHzm4Y+W1QN\/rIAOL5rVibdZ+8fCSpY\/KpvPM2k2HozP5tvQghqrOdRhJl83MTlZ3kiHTEQvvfSSWWlSN6sjP9ujDdpkEuQPZNSo\/527YYVpJ03kiDzhzwnZFSGmEiYWZMuEk5O6wikDqPG9oQyydL9HngFX2w+7MiUdXspAmKqCTX7kByMWCdQFuRcXfJfx+ovk94wJlXEiW0A2UJ9YZDGBkmcnbZ4hb5y0SJC7XvpF\/9z18h1Dm0FG\/K3xvSCfv3nMfzx7KdjfMd9PvqdefhOP0gffE+smzlgYE8RzVl1QwMlKOlHKY2WFnd82B\/gAQjZuQ\/vHxpfUbYPmC0saf4gAlZuPPMoz2VobP3HIfqHtxEAaNuHp06ebvR+eSfOD+vTpkwFsmLSya8eOiz9m\/qiz4\/fmu+UMINjxIRs0G\/iZqJiweM4JYZZgtWzLWgCycXcYymrdzZ\/VM32m7\/AwFsbEM8BqAZY0L+Aidws6WckV2VmzFZMmRLxz587GFGtX6oBa7969jaZH+0zEkfyeWWClr+wh0AZkx8n4iNt3QD\/te2aSBFTJZ2KkrzxHgtxaHP2if7Zeqwnwd0VfkGX37t3N3i087rLELdnvO3\/bWf29W\/5ohvz92TFaMx7u\/Wj1WfVDAScr6UQxD6AAMGgS8OFLybObWCUxeZCGCsszxMqJNJ7hgVY6m32kkUc6kwrAQpolbNb84RFndQIfqj5fJMpTD3mRJv7omPBtvbZt2oeYPGyeO3RPNkzW7jye+cNkH4Y63GT\/0OFhf4HJiDEyVvjcsrF\/PPDmhJjErExpBwAKVg+TMXkABYDBM2Yt+sTECUCQlhXZ7wETP32Hl\/fMmKiHfL5X7HfwnbI8pJMPIX\/KBXrnlo9+weMlK0+37HkHxBk\/+eF+z2z\/A30PkK\/dh7F9Yww80zfGxzjZ46R993t294t8+HND9MW+a9qnHxDP7nrt+N194f0wTvtu3Pz2mb8\/6iNOnTxD\/E2TxjM8PEebWBCzMKZdvj\/0hb8nxkhaIIJPASeQZPIgzU6mNG1XhDx7CbOTe8+BfL60pJFHHMJs4rbV88fHlxxe8iH+MFmluvlIJ055nv0gnBGOfTHDq939B24n6\/BqELMh3KlTp\/TVpS2PXJAhK36bltPQmpDcQBKoLruyDbbACFTGpjFh8k5tnJC+MwbGQhzieejQoWInpkA88HnfeaD64fMS7ySQPOkbmg75oX7P3njjjUzvxdsecb7ngcZJGuODh3YxIzIu4paIk06+TctN2MfR1C3oUA\/y5u+M8ROHgo0fXve7gddLWY2VPC9\/tOKMCZdp9zhZ2DF2+gCYolEiZxyBSIMUcJBClImXwJcedd9+adxp9o+GSYLVDHw2ja6608mDhzTy3ARokA\/RHnXAC7n53XzwErf1BOqXzXOHjIOytEMZdx5x0smnD5aXeCByt++uh2drosILyWoA1BmoHpvmHS9\/LACtzSf08tCWm2yfKUd5m2fTGR\/jJN2muXkZE+3YNPqOFsCkg3ZLOShQWdK9RFu0SZ0Q5eDhvTIW0iCeSSPPEnHSybdE\/2w+YbD6yfMS8mBcti5C+kYdbl7aIM8ScXe+tx5vvpvXOwbGQ5qbh2fqsO0REifdEvFQ0hkLY4KX75st7+0z\/SA\/EK9tizogeN19tvmEtn5CeOClDMQzaeRBPJMG8UwaxDNpEM+keYnvDXXy\/hgL+fBSBuKZNPLggZcypLllYtMZO8+Mn3z4bBrpCjhIRCluJGDNE9iKsRnHTcc9HaXvjAGzBOYJT7ZGVQKSiCJQwEnEt5rAY2KlhZ0ekxymuXgdqt1YZiyMKV7Hof1WCYQjAQWccKSlvDEhAauiW9U+JjoVZicwm2BiYCxhFlV2lUDcSkABJ25fXYx1XLujElAJqASykYACTjYC0myVgEpAJaASiIwEFHAiI0etJQsJ4KOvdOzXXVUOkZdDFl+9XGVF8F2Zw7HRrC9XA\/exsAKOj8LN66o5OAfRDw7uBTtMiL88J8U5EQ2vH3Tt+zvFT6LPj7SsL34T7fRqc6H4SbRx2mmniZ+USG0wFr+oxcf7xQ+iv0+2bSB+EHXHKingxOqbiWK\/8JfHb143sKModG1KJZAPJaCAkw9fenZDjnb+lPvOlv6tjv1+D+EfT10oEOn0xZ3GM2m5oQf6DZGJy3bJ2EVb5f8e6pWbqjKVPbthU3njm8Xy8W87ZeDEORnyn3x7gtz77OAMaRpRCeQnCSjgxMjb5uQ5Ji9MX7ZLmLi4LoK7x2waJjKIOPleu7C7PDzBCD7KUpfXpEaaJXgg+kYfbX30ib6RBw0aNEgwy5FueUIJAZBTTjwhnbVC8cIyZMZ6OeXpeXL1sF+lzbnlpW71EnLru0ul+9jl5rlx7WO\/DJpeKIyHS1t3lHpNr5BXHu0kg564X5r8vbWc26hZGDVkzXpJyw6yOyu9yAAAEABJREFUbsXv0uHM0pJ24IDc+MAxQAN8zolgO1n3QnNVArEpAQWcGHkvHP7jTi33lS3VqlUzP91rL6oEGLijiOtdmNi5Hpz7ozjPAQEAhORlNSzABj7Kch4kEC+XBdIOfFw5z3XoXBAJL\/3g52cBGpt\/xhlnmL6SHyoBJs1OKS2LNuxNL1KjbBG5v2lVo+EARrXKFzV5b\/9fHXmp7cmyYG2qzFqxy6Tl9GPP7l2ybdMGQ9RRvlIVgojQa\/96QJ65o5Wg6SQXKSIbVv0pTVt1lNlfjJdfZk+PSBtaSV5KQNvOjQQUcHIjvQiX5U4tJnauPUGb4Apwrj2pX7++aYlfAOSBG4i544h9F0LSIMpzNxfPwYgbXQGJ7C4N5EJCrpGhHvZ4iFepcmxi5icPuJiSyxZtvvuCPtJCoXsuriLT\/9gpO\/cfMuxoLkUKFTAaDtoMYHRaxROEtDv+s8xoOKQBVKZADj+KlywlgAzEcw6rCVoMgOkx5H2TP2PCBwJ9OKS\/ietHfEugca0SMqx9LUlpW0Nan11WhrarKfVPKi61yxUxaTZvoJPf4\/IqAn+4I+7y\/Bvy6ND35SzHPEvZfzz2nNzdJ0UeTnlPbu3RT25+uA\/JcUkKODH02gAXJnI0Gn5kietb0Hq4cwutAo2HiR8AsN0mHVMW2gZgQhmb5w3RjgAzQInbqb357ji3wKJ1udPsM8Djzbe\/3WF5sgsBjSqlkuWGC06UJo6JrMWZ5aRSycJy6aCfJeWbdbJp90HZvf+wqeb3LfuMVuNOMxk5+Phm\/Afyw4z\/ysMvDpd7+7wiaDs5qCbLIgDMPy6sJst+mitPOvs2WTJrZlxJoGSRgqa\/JZzw4OGjssH5nhYumCQlihaU5IIFhOd9B4+IHBUpXriAVCudLOH8O6F4CSnmLIgKJxeVQ2lppui6P5fIjq2bZPPalVKqbHkpVDhZTq\/X2OTF24cCTgy9MSZ4JnI0GrQZntEyAKGzzz7b\/EY+Zi66jNkME1pKSorw+yBoLZjIABPyj1OGgLw333xTqM\/9g04ZmKIUGffzNjnv+QVmr2amYyKb\/NtfpuXvHz7P7NsAPiT8uXW\/nFWlWIY0gIe8nBD7Nadf0MDs4bzW52FTBeY18xCBDwAGoqoTq9UkUEogCazafkDW7UyTrakHZfGmfQZYKjsLpXrViwl5W\/cclCmLd8rqHWmSlCTSqFbxsEZftXYdObB3r\/y1ab3Ubf53aXJNO0lL22\/qmP\/NZ7J3z24pXqqMnNO4uUmLtw8FnBh7YwAKmkjz5s2FZ0AIbeSKK64QzG2bNm0yPebiSm4a5keN7J1iaEbJyckmP9AH\/FOnTpVp06YJezQ4HQTiyy5tw4YNwtX6mP0sb3ZtW76sQkAIExt7Nc+1qu384W6Xl75ea8xupEG53cP52dlHWfLjXKPhPNh\/iMx09lZIy6pf4eR9+sZLUq32qcZLjZB4OOWVN7YlsHTzfun31XrpOWmtrPjrgPR1nsf+sl1Gzt0qL3y9QR530uev2SOf\/bZDRszaIq9OP\/b3Guqo\/vx1gQx69E55vXcXeX\/g0zLz80\/k2wkfysdDnnNAaINMHjlUJo8aKpPeiU9vRwWcUL8JUeJjf4amMKNZcOEH2fiFTDQTzG7kQwAQpjee0Xjat2\/PY7bEeRt+iAqnA0xy2RbwMPArjrTtdiKgLg9byNF\/vLtUnpiw0vAT4qF2Rt\/5xrRGok0jnWfSckODe90v19UpJW3PqiD\/ebVfbqrKVPbXOTOk86VnGC81QuKWCWcCnApsXMM8loBPze9JOyIA0xpHy4Ei1QwmNWj1skWyb09qpKqNaj0KOFEVd\/aNsT\/DPg3aiAUXQAjzGvs5aDzUglYDHyY19m+6dOkiY8aMcdTvNEH7gScr4hcdye\/Ro4dUrlyZx5CJPo4YMUIw49E2fVi8eLFpO+RKlFEloBLIdxJQwInBV46rcrt27cSCCxM8HmmAjLu78DHpQ\/w6H5qLm498iDKUDVQnaePHjxfKUR5eykA8WyIO2TjecbRJ29B3331nAAfzn+XRUCWgElAJuCWggOOWRkw\/x07nOMeDZ5w1x7GXc+ONNwpaGeAYqKef3VRa\/CTafHnSfPGbaKffuHniJ9HG0qVLxU9KpDYYi180uUNR8YPo7zNj54ofRN2xSgo4sfpmYrhfaEtuc97o0aMFk59bA\/J2\/+EW9cVPor1rR+8Qv4l2elxXX\/wk2jhNL+8M6fJSZOUntRx7WPwg+tyz1YXiB1F3rFK+BRxW6fa6FjbcWbETBnpR9pqXQHnxkoY2Emx8gcaQ3ZgBF0xplogHqkfTVALRkIC2ER8SyLeAE87rYTKFwikTS7yATd++fQXX5VD7xXihUPmVTyWgElAJZCcBBZzsJKT5eSKBYZ\/PFc7JRKrxKV3Okf6tapvqCP\/o00Ag0k2i89HmvApCnCt2nGiu\/n9m5AS5v98QUweHTd+asUTGLd0lhMRNhn6oBPKZBOIGcNwmMN4Rq3bMYKQThzjISBp5mI84iY\/briXMRPBlR7asrYtyEOXII\/3pp58Wd\/20TT5E+\/DYdl9\/\/XVzk3I6D0wuYgzWvGeT3Wm2TW5ktnXSNumW39sm7ZMGod1wUJNDonYc9MXWZUPatPXBBxEn\/f333xf6CC9xHAVsnDRvfyiXUwJoapxyek6LZyoHwGS6kXr6ejmlz1y5eugvhr\/rpdWFw6b26hKTmMOPwZPnyrmuk+Dt73lEfvz2v9LmtFKybvkyaXpdhxzWrMVUAvEtgbgBHC6m5LAhd4Ehci625FQ993oRh7gShs1snrnNmHMpdo+Bje1QTtcziXOmhUkUV+FAXle0y1Uzt99+uzmLwmTLwUcmdyZizrbQD9pmkj\/xxBPNyXz6lVOiTW5k7tq1q2mT\/jFGd5v2ihvapX2ur6H\/vXv3Npv6yAAzGWOkv1yFAy\/EGAjJC9RHDp5yQwE8OA306dPH1Ekcoj94qjH+QOVDTbusTUfz8wF\/Lvop1CJZ8qG1cOHnog170vlqlCsi9zerajQcwIiMEkUKyID\/rpHdBw4TzTE1b91RZn4xTn6eNS29jsJFisoFl1whaDjVTq4jMyZ+nJ6nDyqB\/CSBuAGcefPmmTvA7KFGQg4bsnJn0oW4EobrYJhkAQt7roQXOnfuXDNB8hyMzjrrLLFgw6QajI90Jl97TgYwJA0QbNmypbmCxh6shOfDDz80Z1TgyQ1xIzNjow5uaubmAW5u5rYBwJh0SwALZOPukDM0yIfQpjMG7lqzcW+IFxoyJB1QQe48W0JenOlhvDYtJ2H7zg8Ll2um7tyRk+KZyqTfSL3vGJBgLuP26SGOhtN97HIBjAClvlNWy\/a9hzKVDzdh2vgP5P1BGW+GLlGqjLg1HDSecOvNR\/wxPdRGNYvLsOurS0qratLzskoy+v9qyl0Ny5s+v9iyqrze7iQhb6CT36N5RYHfZIbxceGl18hjQ\/5jSpzTqKl57jHoPXnyrbFy+2P95NZHnjZ58fgREHCYUDCXuE0qrGAh0smP9mCZyDhpbzUawpUrV5puNGjQQJjsmTDtpEgG\/aS\/9JvT8N5JEh5LaBBXXXWV+U0XrpKx6YFC2rHXznjzudEZINi8eXN6FochKZOekIMHyrvbRB6AAHIAhNBuOIjJWK05LbtmAGl4KdOtWzcz9mBl3GOibQAXjZGyaEfBNKNg9QVKR7s5sUp1uarDP+S8Js3lkmuvF9IC8YaSBpCYG6nrnihNTi4lLc4qJ5VKJculry6UlG\/WyqZdabnWaELpR+quHfLr3O8M6+Z1q02oH\/EpgZKOJkzP0YiLFkqSLamHpECSSPHkAlKySEEp4qSt3XlQjh4VKeakVS9dWML5V7XWKXLhZdfIvtTdptgvs2fIfz9+Vw4dPChbN6yV0uUqSKHCheXM+k1Mfrx9BAScPo65hBUzq3QmEkwmy5YtE8xDDJB8wmgTQIAWQ58Aj2+++UYAISb5unXrph88tBMpJqTU1FRjgsIUxXNWfWbihDA3UUdWvLGWh4bBe2Kc9A2ABUwCjQP5MU54ACrKYV4D1CgbCqE9Uo7vBAc+ASzqpO5QygfimTruA+lwflVpeWopWThzmnz72adCWiDeUNLGLdwq5z33g9mrmbl8l0xe9Jcp9v3D5wtgBPiQAPAQ+kUHD+yXy9rebKqvWK2GKOgYUcTlx+rtaQKgbNlzyIBL2uGjwm3RD1x8ovCzBBt3H5SFG\/bJmp1pBoga1igW1jhLlC4rRxy04nvS5s6H5KaHeks7R+tn0fLLrOmy1wGi4qXLZNgjDKuBPGbOBDhoBUzmTESsnHGlZfWPqYqVLRM8k36giczvsVjtpUWLFsY8Rv8wBfErmeecc45s2LDBdAGNhwcmX2tWQgNiHKQHIiZb6uJiSvLZ\/yDMjrz5gCJgjZnL5mXXtuVzh2gu7jh9513YNPue7JhtOjLBXMbYSbOy4NmSBWfAAqAinbppg+dwiO8EpjTqAnioO5zy0eYFhDLcSP3bdvNbO372Y8zrLwt7N7qH46eUo1P30i0HpP\/Xm+TxzzYYenTSennmq43y\/NRN0m3COpM2c+Ue+WzxLhkxZ5sM+m5LWB1btnCevP7kQ9L71mtl3Fuvyvuv9pUnbv67DH\/6YVn283yZMHKITBw5VMa\/PSisemOFORPgMFEyYdoOoj0wGbvNOTYv2iGTKZvhmHLsRLtq1SqzZwJIAhi2T0yeTPTEAUc22EkjnhXRBnsltIEnV1a8gfLs79dYwAIY2EzPqm1AChBn\/4c60RLYpOfZTW7Ni5uaeU8AJONDm8F7zPJboAGkMe9hEuNd2nzK8q6J016oN03Dz5gwVVqTK2k4c1Cn+x2QnlPqdVsrGfTE\/TktnqncP95dIk9MWGHSCU\/pM1fOeHaeMa2ZROcDMLp66C8RAaAnb28lQ3od6\/\/Ps6fLnU1PF7zUCImL\/ktYCZjboh1gWrPjoECRGuimNSsFWrV0kSTsbdGstAEcJnYrOCYvJjEbj2aIpkV\/7MQGQABCrK5xLKAvmHvYW8DMQ4jp6Ouvvxb48GSDJyuiPCZEJmEm46x4vXms+AcMGCAACG1j1tuyZYvRyLy8Nk57mKPQEigDQC1cuNBmm5Ax4yTBWOCpV6+e4H3G+CH37c3k03fSyKNPaKbs8QAUOBwgC1sXjhJ49NFGKBoK9bnHSHvIGqB2OyKYjutHPpaADl0lkFECmTQcJigmI8xUbKIzcRInnZU0Ex2TF5NOxqqiE2NyZuJ0T2yYzTDruPuEqYg9Bkus\/uGBl56ST5wy1IUZipA8CD7bDs8Q6fB4eb1pyAoe2\/Y777xjvNSy0hLpj+WnXw8++KAQ0j\/ahbiR2fJQP+2QDtEH+mvzeSaNPMjWb+tkPG5e5Eqd8MFPPsQzabYccYi24bd1EFIHeUoqAZWASiCQBDIBDkzWKYDDjcRxHsCMYs+XMAGRrpRZApjh0FbcmhHmtVzP460AABAASURBVP3794vVwDKXSvyUVybPFz8JCX52cxnxm2hnwMT54ifRhp83RVN3IrXBWPyiSW0Lih9Ef5+fME\/8IOqOVQoIOKyqWdGyamUVy2rWptlVb14MiD0DiLbRWDAPAYTE3YQmxp4Gk787PZvnXGfTN0x21sRECLG\/1L179\/Tft8l1QzmoAJm4QTC7KhgLlB1fqPl+3hRN3fSjW4t64jfRztXvrBM\/iTb0tujTYuK26OsmFBA\/iHf8SMv64gdRd6xSQMBhEmcytxMOkzsTJ0Q6+bE6IPoFQAKUeWXiQQMErC0B3gA2fcsJYRpjPIQ5KQ\/YcL0NnmihlmdhAYXKr3wqAZWASiA7CQQEHExqeBxhSmNVzMTJJjqb2lRIPqGSSsAvCUT68k5vPy9rc5O89vk8Oa9xM29WruJfdGsgz7f73z1wbS+oLKQ1\/ltZUy95y5+7VCDSTWI8fGgfVQIRkEAmwEF7wQSU23M41IM2hHZk+4mJy7u\/gRYFwQO4kY8mZcnmkZ8V0Q5l4GdF7zapkUdf3Jdfkg+frdPbNrzwkG55vCFt0SZE\/V7XZysD8iHqo02bTr9snVnJhj5Qlj01t3woY8tTLzy0A\/FMGoR2wztlwUCfKUNZ+Nzk7g98ELykx\/PlnYzBTbd07S0P9R8ixUuWcifn+hkwObVi8fR6ul1Z2wGf06Rk0ULpaeWLF5bBU1fKyY9\/I38fODc9XR9UAvlBApkAh7MZaDd28NWqVcvWw8ryukNMSHiz4e3GBEsedTEpW9MOkyFecLg688xZGdxz0aggXIpDOQ\/DhAg\/p+WDmYFoZ+\/evebWASZeXLvZzKdftm0mX+rh0CQXZdJX8gMRbVInvJRhrO6zM9Q5fPhw4w5NPoS3H5M\/MoY\/VNnQPn3J7sJQFgm0A9EW48O8iPs0tywgT+QDgHGmB3nBCwFkhOTRnpcYG9fZwIPJEC2XOolDyA53bvuuveVDjV8W4cs7A7VbrERJeefFp2TP7l2BsnOUhibTtE45+XX97vTyJYoUkhemLJfd+\/93R1uN8ifIA5fVMhoOAJXOrA8qgXwggUyA4x1zbs7hcFYG8OJQIBMRBzHx1GJjnXYaNGhAIBxOZGJkn8K970I6k5phCvLB+Q8mvKFDh8r\/9jgyM1MPhyTJsWDIqp9+cQEmAMT5FPLpC2dKeA5EgAnu4fDACw9lmeR5huzYMEsSh+wzeeHIhrIQEz5955nyhMgUAEPOxC0BLJCNu0PkhKwJbTr1cQ7Hxr0h8uN9kI7MkB3PlgCh3O5VUVf7zpG9vJM6vTS872Oya\/s2b3Ku4vc0ryEzlv0lu1wXgD476XfZvudger2Y1YoUKmA0nEc+WiwAFECVzqAPMS+BRjVOkKFtqsjAlpWl92Unyoh2VaVTw2Pm0hevrSSvtT2W94qT\/2iz8gJ\/uIO6\/q6HpOvzr5li5zZqJr2GjZbHh\/xbnnl7rNzZs7\/c1j2BLu9kAmXiZPWd23M4gAsTORoNkyKrdFb2FSpUECZtNB7aok0jXeeDyQzzFCtmDiZ6JzaHJf1\/NAzAjInSfTA1ncH1QD+CHVYFVJlQ7WROMc7MUC\/PXmKSJw0eQoiy1MEzxNi8bTJOxkteuLKhL+72aMMS9aLdcPYGuVlzms0PFvIO4KUMwM37CcbrHgtjBfzQPimLdhRMMwpWX6B0tJtIXt4ZqA0\/0gCNqqWLyg31q0iTU8pKi3MqCmnetmb9uV2avzhbBn61QjbuOpBB8\/Hyajw2JVDSdXln+WIFhfjBw0fN5Z1c6FmkUJKs23VQjjr\/FS9cQKqFeXkno167fJlY7ZtbKb78aJQcOpgmWzasM5d3Fi6cLGcl2uWdDJw9A0JW5gBBuOdwmJiYhNFoGjjaDM+TJk0yPzOAeQhQw5xGG3byw+wDH1oL5iqeyQ9ETMJvvvmmqQ\/zUSCeWEpDhhZAw5FNKGNAw7Aygx+wBkyQK3E3AQ6ABDwAFeUwryFPN19Wz2iilMM8yS0PABZ1UndW5bLKmxrhyzuzaiuSeWN\/3Cjn9Jlh9mVm\/rFdJv+yWUjztgEIzXy8iQGjyqWKmGyAxzxE8UObyrkEVu84JOt2HpQtew7J4aNHZfm2NKlaqpA80KSc7Dt4VDbuPiQLN+yXNQ5fUpJIo5NOCLux\/Y7pn0INL28h7Dd2uOcR4ec6Fs6aJntTd0mJ0mXk\/CbNYYk7KhCox0yGmEeYUDC9sIK2acHMNIHqIQ1AQRNp3ry58Ew9aCNXXHGFuQPNrtoBJPgBGdsGmkRycjLJAYmJburUqTJt2jRhtc1GeEDGbBK5lw0gABAsK1pZsLbpP3zwEEKUpQ6eIe5Hw8yFZkcc4pk08ogjj1BkA2+oxLvinSFHyli58myJ62uQHWABUJHOWIKNl\/xgxPvku0Jd1EndwXjzezoghNnt5RvOMM4EU37dImg9+V0u8TR+c3nnN1vliSmbpfvkTfLEF5ul39St8vy0rfLwpI1C+sxV++Tzpany5twdMuj7YzeUhzNGtJoR\/R6TOV9Pln+n9JUeHa+S1\/o8LMsWzpdx7wxxaKh8+laCXN4ZjmBC4bV2f8xoFlyYcNmExkyDacnWw4QHyBBnZY4TAWnEsyJW27htsxFOuax4A+WxtwMQcCEm+dRBXTwHIiZ1NAN44IWHsoAHz5Adt1vzss82z4ahyIY6gxF9QJvBkcHyWKChDUyJyLpatWo224A9AEgCWgl3r\/EcCgGumD2tFxtlMG0iQ\/aCiOeWIn15p7c\/U8e9L\/dec6EsnDXdm5Wr+C1v\/SQ9P1mSXgcggzeaBRby8FA7rfd0Y1pLZ9SHhJHAnrQjAjCtcTQhKFID27hmpUArl\/6aWJd32gkM+3wgYnKDJxRBMjmzb8Hq14ILkyCmMvZzWCFTD6BBW5hmCFNSUsRcuLl+vWCSgycrwuxHPma\/ypUr8xgy0UcuukSjs21zUWZWJiY0A0CHflIG8+DKlSvT26TOTp06CVoP+RCAhMcYeTAShiIbeLMi6nH3n7YAENLIQ8bImj0egMI6ONi+6+WdWUlX81QCKoFISSCgSY2VOCtizCTY5dEemIyx8wMUdiILtROYyDC7MPFRhkkQsw+TNnFLxGnHEit2ylEeHkKIZ3jJ89ZJ2vjx44X6AbFAvIHS8NhiQrZtc1EmgGPNZ5TxEn2w\/LR70003ie0fvPSNdMtDnxg7eZbghwde0siHj7qJQ\/SNNELiEM\/uNOLu\/vNMGrwQ9dEP2xbtEofgRVbUBx\/85EM8k2bLEYdsPylviTrIU1IJqARUAoEkkAlw0FxYibMiZhLE\/MUqHTMKExiren4ALVBl8ZoGsLm1NsbKmRK0MibWeB2X9jvhJaADVAnElQQyAY639+y7FC1aVKy9Hxs9ew4Ak5c3XuOs4DFtWROT9ZSzK\/x4HVcs9dvPm6Kpm7EOnPyD+E20M+Wf1cRPoo2lS5eKn5RIbTAWv2hiqyPiB9HflyfNFz+IumOVMgGO3WC2HbYmJbuZb9MTLQRcrGmIkHg8j5ENfciOgQUCzgGB4uSh4eXUy8\/WmVUYjduP\/bh511snY4zGWC4b8J34SYxjzD2XiJ9EG9GQFe34RZe\/PEf8IPo7oUtT8YOoO1YpE+BgRsOcxkl6JiJMSpiWrLsrIb\/tAjCFOyjlj54EAEyIFnmPXKmD63OgOO+Y\/Rvdg0E6SioBlYBfEsgEODRkTUx4fLGfgQcYAIT3E+GAAQPy9Ldd6KOSSiCnEnig3xCZuGyXIZ5zWk+0y71428Wy9s07ZMXrt0v3NnVN8zaNdJ5JJCTu5iM9VDr7yg7S6Z1vpdYFF5siLbq\/Ik9M3WSIZxIJvWmkK6kEspJAQMChAKtj65lkV8CYmlgJE4dHKW8lgLMDiwBLxG2PMKdBVrvB8QOvQy5HRduxccvjNqmRZsnWjTs1iw9bP+Y5PBhtfii3a9uyeRlyN9W5jZrKB0NfMMTzuY2a5WWXjreddXDR6VWk3t8qykNvzZChU36Wy885SUhr4qSnTPpJIJ47XXV2Jj4J41\/Tfz4mgEmR4iVNKUCnpgM83733ikA8N+xwjxASh3iGzxTQD5VAFhIICjhZlNGsGJAA+y1om9wowEIAl3XiAIG7eywOOPuDOzvOEJzPccdZWLj57TM3N3ATAnXTBoc6OdxKPiDGoVzAxuZnd7s25WKBfp49Xfbs2pHeFZ5JS0+I0Yfvl2yQy578VD6Z9YdUKl1Mdu49IJXLFpcDBw\/LLCcP4nnb7v2Z+MIZUpFiJeWbEX3lwJ7dptjKH7+T\/ak7zTMfPO\/ZsU0OpR2Q1T99b4jnEhWqkK2kEshSAgo4WYondjPdtwbQS1zW0T4JieeW8Nrj3jvqAbSIc8kp8XBv16ZMLNH4kcOk9e1dDPEcS33Lri8fPHK1tG98isz\/c3OWrKHyeSv5amhv2bsz43Usc8cMlwbtOhni2VsmP8VPrVJaBtzaSJ7peKG0rFdTht\/TTBqcWlHOqF5WXu\/cVMY\/do280bmZDL3rEunVrq6jhVaWUP9VO6uBXPevEXJtzyHS5NZHpF2\/0dKw4wNS8sQqck2PQcfyHhssLZ94XZrd\/aTUOP+YyVPi6F8B+tqwYUPBpMKKNRT66quvzG3PlFXKGwlwHQ8tW1dutzmN9NwSGhEOJIHqqVKlivmdH3c+7vMclA3EH0tpl7buKLd172PupuJ+Kp5Ji6U+ZtWXji9PkVtSvpBr69aSC0+pKMH+ufnaOQAVjC+7dPZzLr27l0x5tachnk86+9jPimRXNhHzz61ZXqqXLyHFixSWzbv2yYbte6VwwQKyeO12+X7xRlmwYotM\/229HHUGX8zhgdd5DOn\/dYvmyoo5\/5UCBQpJkRKlHSolhw8dlN1bNsiyGZNMHbs2rXXCo1L4hGJSuvJJznN8\/W8AhxUsq2PMI6EQvJSJr6EmVm+RP++B98VeCrcFsFiINPAkltSOjWbP7l2ybdMGQzwfS43tT0Bj\/osdhRBTWqkTkh2zWpoUKVxQGjv7OBDPdaqWES9fbkd2wDGvpW7dIBDP+1N3SKHkIs4K+yJDPJOX23biofxfqQcEoq+YMI8ePSpVyhSTuy4\/wzFxFpMl63bI6G9\/l1VbdkuBJJEmp1WCNSQ6ueEVUsPZL4O5ZIWqsm3171KqYnVpete\/5LRm18nRw4dl0++\/yI4NqyQpqYCcdP5FEm\/\/DODEW6e1vxklgFehBR7udHNv7mfkjEws3Nu1I9NqZGr5ZvwHsn3LRun37kRDPJMWmdqP1+JDwN7NN7+ulVfvbGqI5+c+mS8znf2bri3Ply5Xnytj5\/wppJHn5qNsTrv061cfS+q2TXLzy58Y4vmbEf1klbO3c\/GtD0vjjvfLr\/\/9RNjryWkb8VTum1\/Xyf1vfiuPjJopC1dukz4fzZcxs5fLm18vlhfH\/yQffv+HlChaWCb9sEpe+2KRvDxhYcjDW+5oN5+98IBM6n+PTHj2Lvni5W4ydViQjXM5AAAQAElEQVRvmfHms2LTV\/04Q5ZOnyBzPxoq3496MeS6Y4UxA+DUrl1bPvnkE8FDyd1BNqJZRevq2S2VvH3mXWAGxRxKT3h3gA1nqNymLvI4M8XdeHbfxxuHJxzCnOd1IuDm7HDqyEve3re1kuvqlDLEc172JZy2Hx31nVS\/621DPFOWkLTa94yUl8YtIElsGuk8m8QwPgCZ4f+8JB1ERndvL\/0vq2SIZ6qa\/NLDJv7C30+SGe+8QJLScQmk7j9oTGyrt6YKdDw5IkHa3lTZsvw32eloOVBEKo1iJemAw8Q1fPhw03SfPn1MaD\/YiOZMDl5QABKTm83TMG8kgFbDRn5KSopgSsMDjX0X0r09AoAAIsxuvD\/y3fFo3K5Nm0oqAZVA\/pZAAZFjArjvvvuEVXD37t0DHupkzwB3WvfK9lhJ\/cwrCeDSjCnNEnHbF54hGweI4LNnq9xx7+3alINsWULiEM8QixAAjDqhUG7XppySSkAlkH8lYDQcNBYOArLqZTUcTByADrdFY7qhTDA+TU9sCQQy5+nt2on9znV0KoFISMAADjdBo7nwUwTZVQoPvJTJjlfzE1MCaEeBzHluDcg7cj9vPqZu2vPj5l1vnbRDe34SbUztcbH4SbTR\/vVvxU+iDT\/lRN204Sd9\/UhD8YPoc6uhM8QPou5YJQM4tnN2U9nGA4Wh8AQqp2mhS4D9NBw1Qi8RPif143RASHs8c3tBqDUBLpjSLBHPqmw0bg32uw3qZ4yEfhJtPNH6QvGTaKPlOBE\/iTb8lBN104af1PLTQ+IH0We\/3i91xyoZwMFUxoqVA33ZdRQe9nrwdMqOV\/PDlwCTP3ed2Zudw68h\/BK8f8706G3R4ctOS6gE8q8Ewh+5ARyKTZ48WWrVqiVZrXJZDcMzbdq0gI4F1KOkElAJ+CuBZq06ynvz18mYxTtl+LTFck6jpoZ4dqflpBf9rq4ky3rUMfTZnbVMFe40nk3i8Q94vGnHszRQCWSSQDrg4HXETcLcKMymsJeTtG7duhkXXF0Je6UTXhwtBhMW7swQz6RBaDc4cPAe7HkogJ5zUPBasnm0zLMlm4\/7s9uxw1vHxRf\/7x4m2qUPdrFh6yIMtb54uS0aecU7NW9zs8z8\/FNpf0ZpWbf8d7m4RQdDe1N3mTRC0nIyzvLFCsnQmdukzoBlcu1bK6VRzWLSqEYxk0Y6z6RRN0BzSvlkHpVUAiFJIB1w4AZImOjwQrMTjQ0xpWGvZ8MYXqWcSQAQ4EwT3n7IE8KciVs6pi1czzlPw7ka9kUAA25mZjEAL0QetzlbgKAnxOfPny\/kR+J250jXRx\/zmBKm+afvaCWv\/euBDOPhxoS0AwdMGiFxEwnzo0bZwtKlSXmj4QAolUoUkgOHj8qcNfsM8Uxa67NKSdPaxWXRpmNthtmMsudTCWQAHGSAWzRnNZi43MTkR75S7iSAdx9efu5akC3kTrPPgJB3f2Xu3Lnm8kzLQwhoRfJ250jXRx+VIiuBjg\/2korVa8p3kz+WDwb1kz07dxgzGyHxcFtDcylSMMloM49O3mgApV61EwJW07lROZmxYo\/s2n84YH6iJjaqWVyGXX+SpLSuLmdWKiqvtqkuLc4oJadVLCqDnOeP\/lFbBretLgNbV5Mel1YS+MOVRbeX35Zeb4yR85pcKqfXbSSPDBwljw0ZLY8Oek9ue6yf3PLI0+FWGTP8mQAnZnqWoB0BQNBuODSJ9ogpCy0mu+GiGWEmo0xKSopgdnOXQStiseBOs89op9787G539vLbughzUh\/llCIngXufHSyXXX+LvP7kA\/LL7Bny1NsTTOWY2XiwcZ5Dpdmr9srlw1fIq99tk02ph2R32pGARQGhKiULSYdzS0tjx+R27eklBY0nIHOCJZYscmzKLOGEdzUsL\/sPHpFCDkgv3bxfZq3aIz+t2yffOkB89KhIseQCUr104bAlkOosHFJ37ZBChZNlyYLZsmDGl5J2YL9s3bBOSpWr4KQXljPqNQm73iwLRCnzmPSi1Jg2c0wCmCXRHjF9kQKABAMewIg8zGiAgC3HM2WV8p8E0Gxqn3medGp+hgEbK4HN61aZRxuaSBgfgMa3955swAOzGUVXbE8TtJ6GJ50gEM+fLd0tF6T8YfZ5Zjkg9dmS3TJ+0S7YE55W7zgoa3celC0OIKceOCKVSzqTv6Pd3H5hOankPC\/bsl8++mm7rHH4mFwbOhpROEKpedpZUrR4cSlQoICcXq+x0WbObtTUVLHmj8WyL3W3FC9VRs5t0tykxdsHMom3PidMf9F2MJdZ4GnQIPPvjNg0eKzZrWbNmpKcHPpmbaRvd450fQnzQqM0kEZXtZKTHcDBIw1Cm5k2brQ0ueZ6Y1IjJB5udwANzGQvtqgs\/a+uJF84wPLOvO0ye\/Ves6\/TqWE5mfDbLkETCrfuROFHk+n\/9UZ5\/LP18uQXG+S2D1bJ81M3ych5f0nKjM0y5ucdUtzRbD5bsktGzNkmg77dEtbQVy1dJIMf6ywDH7lD\/vNKH\/n3y0+lx3+ZPV0mjhwik0YNlQlvDwqr3lhhVsCJ8puwGgtef7ZpCyrszXC+iXNO1apVs9kGXAAZEiiPE0E4gBPp250jXR\/jCo\/yN3fXlg2NNxrmMwgngukTPpBb61cz6YTEcyKlXlM2Gc3lrJd\/N6Y16giURjp024drhXyelY5JYI9jigSY1uxIczSdtGOJEfjctGalQIDSvj2pEagx+lUo4ERZ5mg1I0aMMN5k7MdA7du3F9LIYx+GO+3Y42HPBkcAeKxLOua3r7\/+WtjUr1+\/fki9p16837jtm7qoY\/HixZLTX+ikPvqLeS8S9YU0CGVSCagE4l4CCjh58Ao58wSgMGFDPJNmu2L3ePAWBIBsHF4I7Yg8a2IjhGx5QuIQzxAggfmO8tCDDz4oxGnX5uEWDy\/lIJ4tEYdsnHL0m7ogvS3aSkZDlUDeSiCWWw8KOJhu2KxmBctKmzghk10sD0j75r8E+A7w3eA7QWt40GV3WzQXLfpJ9MPP+m3d0WiHNvqPnyd+Em1MaiPiJ9GGlZtfIW34SZOuLyR+EH326\/1Sd6xSQMDhQOGAAQOMmYcT7nSevYUPP\/zQmIKYcEhTyp8SQOPCpIdpjgWJ9aBza0BeyXDRop9Eez1a1Re\/iXb8HAd1J1Ib100sJH4SsvKTWo47Kn4Qfe5xnfN99YGoO1YpE+CwWm3evLm5wgazibvjxJlguIkAPneePkdXAlxVg5ZBmNuW0VSoi4VGqHUBLpjSLBEPtWwGPo2oBFQC+UYCmQAn0El4rzRKlSol8HnTNR6fEvDu4cTnKLTXKgGVQKxLIBPgYDrDLZfT5IE6Tzr58AXK1zSVQCxL4Jl3Jsj9fYeYLp7bqJm8NX2JjFuyy4TETYZ++CqBfledKEsfOdnQ5Nurp7fV+swSQrxRjRNMmuX7tWtteeiisiYtn30k3HAzAc6KFSuEnx\/g8kaviYW9G9LJhy\/hpBHHA8LEiVMHJk9LmMkwl2F245nQDpF00njH7mfyR40aJZZsXdRNG+RD1DV9+nRjeoUnHm6LHjxprpzbuDndN9S0ZQfZu3uXtDm9lAmJmwz98FUC5YoVlGGzt8tpLy+XFiPXmrYAFADGXh0D+FxS+wTp8flm6fXlFrnq1OJigcgU0I+4lEAmwGEUuMd27dpVWrVqJbi+Vq1aVdgYxl4\/cOBAIR8+pdiRQJ8+fcyFnrwjiPdH77iFet68eYJWWrduXZIMuQ+bmgTPBwuLSN4+7ak+6tHmrTvKzC\/Gyc+zpqW3\/dfmDZKWtt\/ECYmbiH74KoEaZQrJfY3KGg0HkKExTue\/9O1fsvvA\/+5v43lT6mGB4KlUoiCBUhxLICDgMB5r12fysgT44DhAvlJsSYBNe8j2iveHJxlxtFEOk7qdPTg0Sj588HiJPA6dkg4PccypxNu2bWsA7I033iAq5E+YMEFMJEY\/po3\/QN4f3D9D70Yfv2EZkxo3LBPPwKCRiEsALaVIoSSj4aC9oMWgzfT\/Zpts33c4Q3toO4AMxHOGzDyKNKpZTIa1rSYprarKI01PlBeurSw3nFfaXGfz5BUV5ZmrKsnLLavIwOuqSo\/mJwr84XS1fOVq8tALb8ijr46SU885tkC85ua75fGho+Wxwf+Wf\/bsL\/\/orrdFhyNT5fVRApg9MXFBaCm2qQULFgjOHhdeeKFgQkNrRYOx+d4wNTU16K+6Ajze\/Oxun\/bWHwtx9nPoByY1QhvnWckfCcxevU+ueHONvPr9dqO5oMUEamn8b6ny7Yp9MuCaivLU5RUyaD6B+KOVVjL52Bq9hBOeW6WolCxS0IDNOc5zzbLJJr5lzyE56vxXrHABqV6qsITzb9vGdTJzyjhT5MiRw8K+4mkXNJAt69eaa21Km9uik+XM+k0MT7x9HJOeq9dMRtj2mbCCEfnwuYrpYx5LgD0X3hfX12BOa9y4sSxbtiy9V2im69evF8xq2ZnT0gvlg4fN61abUdrQRPTDNwmgzczoXEMI0VxoyJrMeLaEJnR+1SJmD+fpr7ea5EB8JiOKH+m3RTugsn7XQdl14LBUc0CliaP57Nx\/WPYfOiI\/rN0na7gtOkmkYY1ix3sXWlDrtLPlomvaypHDh6XJ1W2lbtMrpUBSAalco7b8+dtPsjd1l5QoVUbOa\/K\/vcjQao4NrkyAg3mEK0+YsLzEPg4r2969exszSmwMQXsB+KOx8H54d7xDNvi9v5mDRoNZrUmTJuYuNvhyIr1EuS166rjRzh\/39cZL7aJrrhfiOZGHlgldAm7Nhf2bL3\/fI2g93hpI+2n9AUHDyYrPW87v+NItB6T\/1M3y+OcbDfX8bKP0\/XqzvDJjqzw8cYNJm3n8JxtGzP1LBn1\/DCxD7dfKpb9KSo9O8vLDd8h7L\/eRkQN6yyvd75S+nTvIsoXzZfw7Q2TCyKEy7q18cFs0zgKsktmIDlWAyhc9CbhvmO7Tp48AQu7WuY0as1qtWrUE8HHnhfMcz7dFP\/nPVjKk9\/1muOzr3FSvqvFSIyRuMvTDVwngdYaH2tkpK4xpzTYGGLUYuTYdgILxWf5YDfdwW7QDTGg5UKT6yU3REKCUb26LZnXLRMaqOlKC1HpyJwE0FfftzZjWqBG3Zfe7go8FA1oq4ANPEMoymXrc7XHFTW5un86yMc1UCagEEkYCmUxqCTOyBB8IezJXXnmlEDJUQrwIrRkUjzXuPIMHgIDHEqDjTuMZPjRYeCgL8WyJOGTj3vb0tmgrGQ1VAiqBYBIIC3DQatiU9k5YwSrX9NiSAO+vQoUKMnny5Fx1DE84t+MI+0WxcFv0gAnzxW9CcH7dfGzrTaQ2Jl53SPwkZOUnTWqTJJkoAmn0ecBE5\/vqA1F3rFImwGFSYjLBLOMlTCccIGR\/IFYHpP0KLAFAgvf3yy+\/pGtFgTmzT0VzYtFBfXxHcFbATOfWgNy1WK1Lw8bmtnWVQ2Tl4P6uPwax\/wAAEABJREFURfI5nt9TJOUQyboyAQ53pAEqTCKBBM4Pf3GQMJKd0Lr8lwAgwfskjERrgAv1WSIeiXq1DpWASiBxJZAJcLgFGk8mt8dT4g4\/P4xMx6gSUAmoBGJDApkAx2o4sdE97YVKQCWgElAJJIoEMgEO5jJ+2RPnAG4ETpSB6jhUAioBlYBXAhqPrgQyAQ5OA3fffbdwSr1bt27p18+zOWwJpwL4ottVbU0loBJQCagE4lkCmQDHnsmwm8GBQs5swBfPA9e+qwRUAioBlUB0JZAJcKLbvLYWlgSUWSWgElAJxLEEDOBgHsNMxlmNOB6Ldl0loBJQCagEYlgCBnBiuH\/aNZWASkAlEIoElCcOJKCAEwcvSbuoElAJqAQSQQIKOInwFnUMKgGVgEogDiSQAXC4bdi6PmcVst\/Dvk8cjC9mu5ifOpbVd0nzZgU8eqByCV0u+elvKd7HmgFw+P2UQG7Q3jR1i4731x79\/l83Pkn8JEbUYswB8Zto59oPU8VPoo0WH+8TP4k2rnrjd\/GTaOO6iYXET6INpfiRQAbAiZ9ua09VAiqBxJWAjixRJaCAk6hvVselElAJqARiTAIKODH2QrQ7KgGVgEogUSVgAIdratiXidRvpSSqsIKMS5NzKIFGNYrJ0DZVZOB1laX35SfKiHZVpVPDslK5ZCF54dpK8mqrKjLg2sryipP\/aLMKAn+4TTWuVUKGta8pKW1qSP8W1WVou5pyR8MKUjy5gDx5VVV55ppq8krrk2Rgm5Okx2WVBf5w24D\/3KrFZHC72jK4\/cnSv2VNGX7j36Rzk0pkycttapn4q9fXlhSHHruimtNOSZMXzgd9G9a+lqS0rSmtzy7rjKWW1D+puKlioJP2ZseT5VUn5LnH5VWcNkqYvHA+LqlTQUbd3UA+uK+R9O9wjoz4Z3257eJacnqVUjLstroy9sGL5LXb6sngWy6Qx1ueIU1OKR9O9XJK+WRJaVlJrj+rpLzcoqK8el0leaJ5eXmtTWV5sElZ815s+lOXVzD53S8pJ63PDH8sYXVMmaMiAQM4UWlJG1EJeCRQssixr18JZ\/IvX6yglCxaUA4eFtm4+5BMWZpquNftOihHj4qZiKqVLmTSwvlIb8Np68ulO2XT7oNSqECSnOsARK1yyUL+5tRDIultFJac\/Dt8RKRMsUJSpGCSJCWJofIlCjv9Lui0UVCSCyXJ2p1pZizFCheQ6mWSJdx\/JYsUNEVKOOHBw0dlgzOWwk57JO7ad1h27T8kW\/ccH0vhglKtdPhtfLtsqyxYtV1m\/bFNXp\/6p+zad1AOHzkqSzbsku+XbZMfnbwZS7cgLinu9KN6uWI0HzJtcN7tqh0HpXa5wrJt72H5c1ua089CMmfNPinhvKNzKhdJTz\/otLvv4BEp53w3SjvfjZAbUcaYlcCxv\/iY7Z52LJElsNqZeNbtOiRb9hx2JjWR5c7kU9UBlUcdbeaa00rKYQdpftt0QNbsPGgm8JxoOKu2p8m6HWlmIm59Vhk5pUIRI9LGtYrLTmeSPnDoqCxYu0dWOzxJSUnSqGYJkx\/uRzUHQLY5k\/1few+ZiX+zAwZHnf4\/1KyK7HUmzY0OcC5ct0fW7DggBWinVslwm5BV2w\/IOge0tqYelMWb9hmQrFyysKOZVZFiDmgnJSXJnFWpzlgOHJOXo92F3YhToFzxZFmwcrvcdlEtKVAgSepULiF3NK0tlUsXdYBnt7w\/e7Ws3rbXaSNJGmen4Tj1uf\/fk3ZEALCd+48ICw0WEdv3HZHTT0x2FhtHpXGNE4yGS\/p3K\/fJyu0HhTLnVyki9asXdVelz3EogQJx2GftcoJIYOmWA9J\/6hZ5Ysom6T55own7fb1FXpy+VXp8tlEenrhRZq7aK58vSZU3526XQd9vC3vkSzfvl37\/3SA9J62VbuPXyD9Gr5Dhs7bIK9M2mTjp369Ilc8W75QRTvqrMzaF3QYFvlyyQ7p+ukJ6Tlwlz321TnpNXm3C\/l+tTU\/\/fvlu+ey37U77myRl+gaKhUVmLF+td8ayRlb8dUD6Ou2M\/WW7DJi6QR6dsFq6jV0l36+gjR3OWDbLq9M3hlW\/ZX5q7CJB03l2wm\/SbfRP8uSni+TtGSvk5SlL5aO5axzNppBM+mmDvPHNnzLwi2W2WMjhoJnb5c15O+SJL7bIY59vkd5fbpGeU5z3PuMvGfjdX\/LghE0mfcaKvfL9qn3y1vydMmz2Dpm\/dn\/IbShjbEpAASc234v26rgEWN0CTGscbQg6nhzRwLThANMaR8uBIlq5q7I9aYdliaOZrHE0FciVFbHHaIxlz4FDjqazy2g5aDoR63yAin7ZeMCYWP9wtN8A2ZoUZxJQwMnwwjSiElAJqARUAn5JQAHHL8lqvSoBlYBKQCWQQQIKOBnEoRG\/JDCx9VHxk+j35PZFxG+inc9uLCF+Em1M7nCC+Em08WXnUyUcCpeXNiZed0j8JNpQih8JKODEz7uK654+0rK++EkI519tLxS\/iXaeaddA\/CTaeOr6BuIn0cbb\/7xI\/CTaOO2008RPog2l+JGAAk78vCvtqUpAJaASiGsJJC7gxPVr0c6rBFQCKoHEk4ACTuK9Ux2RSkAloBKISQko4MTka9FOqQR8lYBWrhLIEwko4OSJ2LVRtwSuv+sh6fr8aybp\/IsulT5vfiovfTxVnh05Xu7s2V9u6\/60ycvpR406Z0m3ge9K39H\/lbrN\/m6queqmu6T7oP\/IIynvya09+snND+euDSq9pcdzcmO3PtLhgd7y8KD35aqbO0vlmqfI\/S++LV0GvJUe3vTwM3Jmw6YUyRF1ef4NeXTI+3KWU0eVWqfIo0M\/kJ6vj5EnRoyTWx7tJzc5fchRxU6hv9W7RG59bpR06DVIrr6nt3ToPVgatLpVSlesKjf0HiL\/9+xbcsO\/hspNTw+Xa7s8JfA7xfR\/lUBIElDACUlMyuSnBNYuXyZ7du8yTfz0\/Tey5Ke5Mn\/6l7Ji8S9SulwFKVw4Wc6q38Tk5+Rj9bJF8uvsafL7wnmyYPoXcrYzUdc5r4Fs3bBWNq1dKaXKVpBChQvL6fVy3gb9Wrd8iRxKOyBFixWXxfO+lZJly8nGVX\/IlPdeI1v+2rRe5OhRKeLkn1i1hkkL9+OE4iWkWIlSUrhIUaetNPO8Y8sm2b1jm+zctklKlSvvjCXZGUvjcKs2\/H\/+8K3Mm\/hvKZRcVCrVPl2KFi\/l9LeE7Ny8Xn75ZqLh2bFxrRlH8gnFpWyVk0yafqgEQpFAXABOKANRnviVwP69e03nG17eQpq2aOeATHlZ8uMcmfP1Z7I3dZeUKF1Gzm\/S3PDk9KOcs0Jf\/ftvUv+yFnL+JVdKUoECUumk2rLit4Wyb89uKV6qjJzTOHdtHDxw7K6vNCc8qc7ZUrRYCbnhwX8ZjefIkcMy98vxsnntSingtH1mg0tyNJSqtevI\/n17ZdvG9XKBo601vKq1Az5FpEDBQrJ4\/kzZl3psLGc3ytlY0FguvbWr7Nu9Q\/bs3Cb7U3dKmconyTX3PSnnXNZKGMe6ZT\/LtvWrJCmpgPyt7sU5GocWyp8SUMDJn+89pkb98+zpMqLfYw7ATJYZkz+RN555VNB0tjkawbh3hsi4d4bKp28NylWfPxzcV7759D2ZP3Wy\/Pulf8ngHnfJC\/fdIH\/8PF8mjxwik0cNlUnv5K6N7yZ+KJ8MfU4+THlahv\/rPvnPi73ko0HPynN3t5bXenaStX8uljlfjJVJb79q+HIyoD9\/XSCDH71T3vhXF\/nAaWf0K0\/JsMfvMWm\/OnJkHJ+9O1Qmjxyck+oFDee1e1vIuJd6yJj+D8nH\/R6UiSlPyOfDnpGPnu0i7z\/VSf6YN11+mTpOpv9nsHz15gs5akcL5U8JKODkz\/ceF6PeuGalQCuX\/ir79qT60mdMahBmN7\/asB3f74yBdtByIJueu\/B\/pakTog0\/x3Jgb6ps+OM3+cvRcqD\/9UCfVAJZS0ABJ2v5aK5KQCWgElAJREgCCjgREqRWk7UEXp40X\/wkWn927Dzxm2jnyU\/mip9EG09\/Olf8JNq4453vxU+ijaVLl4qfRBtK8SOBaANO\/EhGexoxCTRu3FiUVAZ+fQci9kXVinyXgAKO7yLWBlQCKgGVgEoACSjgIAUllUAsSED7oBJIcAko4CT4C9bhqQRUAiqBWJGAAk6svAnth0pAJaASSHAJ5AJwElwyOjyVgEpAJaASiKgEFHAiKk6tTCWgElAJqASCSUABJ5hkNF0lkAsJaFGVgEogswQUcDLLRFNUAioBlYBKwAcJKOD4IFStUiWgElAJqAQyS+AY4GRO1xSVQJ5L4Oyzz5YqVarkeT\/ipQPRkFeitBEv7zTR+qmAk2hvNAHGU7t2bfn73\/8u\/fv3l4ceesiXETVs2FBeeeUVeeutt0wbhQoVitt2oiGvRGnDl5eslYYsgQIhcyqjSsBnCZQpU0YGDx4sI0eOlO7du0v58uWlXr16ctVVV0W05YcfflgGDBggVatWleLFi8sll1wi5557brA2cpzudzvRkFeitJHjl6gFIyoBBZyIilMry40EunXrJn\/729+kX79+cuWVV8rTTz8tBw8elBtvvFFKly6dm6oFDaZGjRpy2WWXyRVXXCHvvfeedOzY0VD79u1lwYIFuarfFo5WO7Tnp7yoH0qUNhiLUt5LQAEn79+B9uC4BGrVqiW\/\/fabfPnllyaF8KOPPhLS27Zta9Ky+qhTp4488sgjwqrczde8eXOZMGGCDBw4UE499VST9ddffwlmtSeffFLGjBkjX331lQwaNChTWcPs+YhWO55mM0WRS27klanCAAmJ0kaAoWlSJCQQZh0KOGEKTNkjIwFMWA888IB06tQpg2NAiRIlMjQwduxY2bRpk7Rs2VLYR8iQ6Yk0adJErr32WmnVqpXJAXjQkm644QbZv3+\/jBgxQr799lvZu3evPProo5KSkiKXX3654d2yZYucd9558o9\/\/EOy+xetdtz98ENe7vp5TpQ2GItSbEpAASc230vc9wrTEpM3QOEdDHsbaBNoLbfddpv07dvXaBbLly83JjX3ns3OnTuNWY39Fkxr3rrcccDp\/vvvl3fffdckp6amSsWKFeWCCy6Qb775RqZMmWI0qLvuuksAuy5dusg111wjmNR69eolW7duzQB+ppIAH360Ew15JUobAV6JJsWJBBRw4uRFxVs30VTwNEO7YPOf\/rN\/cu+998pFF10k\/\/nPf8x+yjvvvGNA5o477pCJEycacLnllluMGY0ymMPYv9mwYYOgWWDOIj0QAU6HDx82dT\/11FNy6NAhARwAnpNPPllEjpXasWOH\/PTTT1KhQgWTwETcunVr40Awa9Ysk5bVhx\/tRENeidJGVu9G82JbAgo4sf1+4rZ3TOrsjzz22GOybds2M44GDRrIrbfeKnv27BGAhsSRI0fK4sWLpVmzZgYgiFerVs24K7\/\/\/vvSp08fWYOruZEAABAASURBVLJkifz73\/+WYsWKGdChXDBatmyZrFmzxvzCKGDFPtAPP\/wg55xzTgZvt5tvvlmeeOIJmTRpknzxxRfSpk0bs8\/DXk+wut3pkWoHEID8khcg\/9xzzxkt0q82WAhY2USjDduWhvEnAQWc+HtncdPjP\/\/8U66\/\/nr55JNPpG7duvLhhx\/K+vXr5YQTTpATTzzRjMNqIYAJIICTAFrQ9OnTZePGjfL8889L7969ZfPmzQaQChcubMrZDw6G9uzZ0wAUAFemTBkZPXq0HDhwwHi3ob0QB+Qw4RGnLGY36h0\/frx8\/PHHcvvtt8uwYcPICkh+tUMf2E+iUT\/khcaXlpYmjRo1MntbfrThfSfRaAN5KUVWAtGoTQEnGlJO4DauvvpqM1HXrl07fZRM6uzdNG\/eXBYuXGg0k5tuusloHmgUgM11112Xzo8WMnPmTKlfv77RQtAeOPQ5ZMgQ+e9\/\/yuVK1c2gLB7924TtwVpg4ObtANgsZoHfH7++WcBsE477TQDeDZ+xhlnCOY6W\/67776TV199VV5\/\/XVZuXKlcZ225j\/LQxjJdtauXWvOF1GvJbzlALz77rtPfvnll1zLC\/kyTisvzJe7du0SzIaYJyPxTrxt2LEgK96Bn23YtjSMPwko4MTfO4uJHgMCdCQ5OVnYV3Fv6P\/zn\/+Uzp07C3sdTOpM\/mzc40HGngor4BYtWmQ4bIkWhBbC\/g714r329ttvG3MXpjXA480335QVK1aQbTQm2mBiQ4sC0Nh\/sQdFKYNWRB7aCXWtW7fO3GBg+24qcn3Ai+s0\/DYZzSyS7XjbYN+KtpAZ54QsOOZGXh988IHRIDncirw4y8R74IwTWh7PuX0n3jYYAwT44+0GcPrVBu0oxacEFHDi873laa\/xMmMCZ3L57LPP5McffzR7MBdffLHpF\/sluBkz6ZCAKQ3wYYVt45zwb9euHVFDTLR4tbHZTwLmLQ6AUj9aDqY3wKRr164G4Bo5JqIiRYrIuHHjjJszdZGPuQ7ww\/X5008\/NV5qgBF7C7hBQ5jqaCMQVa9eXZj8I9UO2h7jYuVv23O3AQBh\/sP0xeFT+plbebFn07FjRwP4mA7ZL6N95IVmiTYaqTbmzZtnh2VCTKbsSeFV6FcbpiH9iEsJKODE5WvL204DAKyamdjpCdrE0aNHBY80JjMmG8xigAT5rLLZmD\/llFPMvgomtPnz55uDl4AWPBCgRGgJvpdffllefPFFo9kwaWJ+wiyE19qvv\/4qmIoef\/xxwcWZNtivYSVP3wCcpUuXGkcD0pgc58yZY6vPFGLuo6+RbIfJ1+2t520DTeGee+4xe1SAD9oVfWAsOZUX7t8MjlsCMDXiKo65kUVC2bJlzTuIRBtofmimgD3tQbwXQDZS47DfIepWin8JKODE\/zuM+gjQRjCXYOZikmRlPmPGDOEmYeIAQs2aNY0mYjvHavePP\/4wJi1ACWAAuAAEyxMs5CoanAH27dsnq1atEoAD0xyaFmY6O5kCToAQkxReZ2hcbMpz7gYzXrD6bbof7aCx4MxgvfUCtcEkDThyZghtjP7kRl6UP+mkk4x2x94YMiHNHnxt2rSpcU3PbRvczsCB2gcffFAggGb16tU0JZgHechtG9ShFLYEYraAAk7MvprY7hhajXuPZNSoUWaVjtmsQIECwuqcCY6Nf2z6aC94hAFG8ABaL730kjDZBhopYMFN0ezlADCsotl7wLHA3iTApNa4cWPjmIDbNPXgoku\/cI1Gu8Alm0mfvEAUjXYAO4AYbQCngUBjAXAAX9zDw5UXEz3OG1zrQzvE7VgBMftMaPeM0ADZMwvnnaD5oZEBNBzcRc5olmirjAkXdkypLAzsPlm4750+KiWuBBRwEvfd+joygIJJkgmNVTlxTDlHjhyRRYsWGY8ozrSgBQE6eIIBAhzwZB8lWOfQZLgxmv0b9hvwtgJ44OeMDhMYgAVw4e7L3geHOtkMf\/bZZ4XVO84FmHswX1EuEEWrHds2zg2Yt5AVgOAdC1oZ2gD7LLhJ81yqVCkJRV7IljNFyIu9J+SFyYzJH888AMz2A3Ag\/ayzzjLXALFH5m4D4AJMMInZMvQX2XKDN+DNuSbqxGRHHO0NMAW8e\/ToIRy0xaxqy3vbsOka5j8JKODkv3ce9oiZcDBLMXHgCUbI3guA416VY+bCbIY5DQ0HE1eHDh2EVfTvv\/8u8FqTi7sT7mcmMTQXTGGYnwASnuFhEmVvg\/0Y0tn859wOEzmTNJMgk+XUqVNhz5L8bAd5\/d\/\/\/Z9xtwYMmMTRzqZPn26u2cEM6B0LnZ02bZp8\/vnnxg0cMM1KXoyZNjizBHii3VAvwIbcmPx5T2h5vDt4aAMNEYcNND+AGqBzv5OSJUsa0yhXDsEPoQ1deOGFxoWc\/SbeB1ob+2l8D6gDubNQ4N3zfrjFgUUB5cl3t0GaUv6UgAJO\/nzvIY+ayZO7zjiUOXv2bPM7Mtjt7777bmEyYyXOqpx8tA8AgAkNEwuNsAIGeCA8x0jLimrVqiWAE5ds4m5NvWhITGhMetTPnWs4KGDGIw1TD6Y0NB+0rKzqt3l+tcPEDsggHzzmuDWB+9oACGSFjOgnk7F3LBxyHTp0qPlpBm5kwJRo++sNcUcHYDAvsk8DL\/LFI806cAA4kydPNu7n\/BwDTgOcbwJs6F8gTZNFA3s+aIq4hNMuXoeY37gOiHHwfQBY6ANgxHcEPrQcNC0WAnw33FoO+UoqAQUc\/Q4ElACuu0wuTGpoDkyEzzzzjLnvjEOSbErj7suqHM8vVs5cuolnGWYbHAPQVAJWfjyRVTi\/uslEy2qZZOpmXwZtAEDBvZcVMzc54yRQtGhRczknXnIcPnR7w1E+EDHhA1oAAdoGPH60Q71M5PQLDQotATMXJi7AwGo1aH9M1IAxbsuhjIV3AciiySBnyuISjks1nme0DVkHDt4Z+znIF40EEMf8iLZJ3wA++L2ENgIQJiUliTX\/oZ1RjoUE+3Jnnnmm4L7Ou8Zkh9nT1gPw4RBSsGBBKVeunE3WMMcSSKyCCjiJ9T4jMhrMVW+88Ya5DgXg4eoSVq3Y9XFRPv30081PBnC1PxMbK1tWwEyIrNw5aQ4YZWVGYeIEwJicqYNDigDKCy+8YH5GgP0fDmFyQJQfY2PCw0zDyhqQQ0sADFm1ZzVo2qE\/tANw4U2FGSjS7dg+cFMBm+ZogWgfaGZoGWgb3CSAloPZEVdpQDmUsdBfnDTYoEceaBGAAdoIzhecP7LaCP0AqHlfyAiNC8BAtoAhCwfAD75gBD+Abw+fsheG\/NkfQptlL+f7778X2khKSjLu8ICgrY+fk0hKShK0O5umoUoACSjgIAWlDBJg9c\/mPxM0rsuskNlo5hoYNBtWt9w\/xmSG6YcfAcNLjIkK4MlQmSfCqptJGBMY19JQnp8HmDt3rtnEZv+BDXUAj0malTzt8MNpOCZwkaenyoBR2gGwuEOMdtAo2NyGmWf2SCLRDvW5iQ11PLQAQs4HoQ3wY29oMbhqE2fyBpgBBHdZAAggcadx8wIb8eyZdOzY0VzVw40JlAVErTbC1TjWtIWcMC2iYWAac9cX6jPAiBZEO\/SVRQZgDxChVfJOqBt3ePbV7CFf0gB12sH0SaikErASUMCxksjHIStotBRWrkxaTBTcw4WHGZMLkyhmGNydWV1jNmEFj\/mFG6AxGQFAI0eONBdsBhIlphcmLsrgIYXJhT0heFlxs8cAWLGCr1SpkrmfjRU8EzcmGiY7npkEKROMOJOD+QwPLzQn+sx+EPyYmwBQxgXooI1wo0FO2qG+QIQc7E0FhAAooMp9ZvCjJQKkbs8w0iFMf\/BiaiQOUR5wRDMBSMij35grMdkB8oAAQIbGRxmIBQD7aGiKxMMlr\/lv+\/btguaGJsO5IjwBeYfIj4UIfaMNtB40HBYVmFZJU1IJWAko4FhJ5OOQSZkJGhMQ4MGkjocUm76ABFoN7s9oPgAQkyYrX8wquC+\/9tprWUoP8xoggKmOyZaJnz0J6rQFMQ2RTt2szNFOWDWzAc4q+s477xTMT5Y\/WMhEjPcVZivqo\/9oDpYf0xTnR9hbYdM7p+3Y+gKFTNZMugAD+YwJIETTwcsP0A1kbrQADLijBSEvwBgtD42TH43DrIWTAJM52gQakNVG0KDQPGiTNijLc06JepEj5j80NMCFPSO0RjRNTJUWaGwbfD\/QcNCwbJqGKgErAQUcK4l8FDIBAixMVgwbkxieS5yTAXTY9+BEP5MXpizSmaTxCGPCxhMKTQigYeM4u4mNVTYrXyZ5wIs6mBDtBj59gJiQAQE2p7mfjX0HgAanAu\/EBj\/EWJiE8WgjjocVIRoV7aAdMBHTX9KpB3duwA7zVajtUDYcou\/sE3FIkn7QT9yGaT9YPXi1IUtMcgAThzTZM8NchomQdwMIsPcFmCInNCW0Dw5kAsycgQlWf7jpLDwAPkAbjRAQwfyJJoWZNauxhNtWvuDXQYoCTj78EuAIwIn2Xr16SfPmzQUwAFAwowEOTGx4UuHVBOAADkxyX3\/9tTnUx0TI+Y9gEw6b44CEneRZoTNR2omLyZLJ8ZJLLjGeULwCwI1NavYn8KgiLRTinA\/OCrjqAjqUpT20HNsOpjUmbFsfgAMwoUmhadn0SIas\/jErMUmjGQBuaIRZtcE+GSY\/biPAFRnXYviRCw4amM7wEiON\/TWABkcKzFyY8tiT4l2RHylCI8WkyvcAIIxUvVpP\/pSAAk4+fO\/swTAhshpmQxrQwXzFKpwJBtABDJiQ2TtBRIALoBOKpxOuy5hd3O6y1IsmZc1AeFIBcgAXAMAKnQmNvRxW1rQZjDBVWTADOLjAk77izMD+D9oZ\/QbgaAdAxQQIqFEnkzJmH1bpaBSkRZqolw19zh8REve2wfkhNAhMZIAJcVy3kT\/vAu2FMuyVYPbE\/ZkxoNGdf\/75wjkaxkX98PlByApnCzRN5OhHG1pn\/pGAAk7+edcZRoqtHbDZunWrEKLNMKmxsmaSnDBhgpBWq1atDOVCibC5j6aCyYyJkzJMXJwbwWSGeYbVPKt\/9ibYL6IMhzyz26dhHwOAAjABHfYYAE60B0xSgA5X5GNuQssBKGkHF13qpy+xQGg8Xbt2FfZCcMQAZFgI0De0QWSCFop2xoFLCBDnJoKrr75a0GaykxV1KakEYkkCCjix9Dai3BecAFjpM0FjlmIlzd4H3QB08LJiL4J4IMIcxaTvzcOkxcqdfRKuX7H5bIrTFl5q7APgHQZg4GHFxEs5yxssZN+IfRHO5lhwoU40G34HBtAhj75ZZwHa4aJQJulg9UY7He8zND60B4CDceGlxwFX+kKfAU1AEhMogIyWwVkczIN4FcKnpBKIJwko4MTT2\/Khr0zyuEMvXrxYypQpI5iiLIhw9iOQKYhusF\/CKXnKEvcSWgirdLyzrHMCLtQcHMTkhfaB6QxzEBMrWo9t19ZF\/PZmna0ZAAAQAElEQVTbbzc\/sgbIjBkzRljdsz+ERoDZD9DBrIYmhaYD6KBNsf9BH6mLdji8GGws8ESb8PpinwwgZFxoYbg+AzzsR3EfHFobbtC4OKPRsbfDvlQsjSPacouV9rQfOZOAAk7O5JZQpXbs2CE4EIwcOVI4cMmEHWiAAAAAg\/MAnmrsubAn4z7lbstRBxMlcepmhc6eCS7D7E2w\/0AeXm5oKNSDmYk0S08\/\/bTgUs0kyzkWJmk0LhwF0MBI4wAp7dM3zIGYpQAd9kSYsG1dsRayVwVwoNHg+s0eFwdF0QIxozEWXLYBZBwCkCGAGmvj0P6oBMKRgAJOONJKYF4mv+HDhwv3ogUbJt5nnMlgRU7IgUxMV2ghTPjeckz4eGqxqY83FfsPOB54+dBScCBAe0HLIh\/NiCtbmHApAxjiYIAZsGPHjuZCSjy2ADI8qCiH1kRZQAeNwB74JC3WCNngYoz5DwBFa5s2bZr5TSHAGvMaCwHk5z5YGWvj0P6oBMKRgAJOONKKV94I9RsAwPSG2YfVNu6+mKrYg2FPJlAzmIoACFyt0UoANi8fWg+u1mzss5dEPgCFQwF5xCEmYBwPuEK\/efPmJAlaDv3A+YHbD0xinHwA0uzhADaYHdFwcHFGO8OpI06God1UCYQsAQWckEWljIEkwITPeZA2bdqYPaBAPNmlcdM0+zi43aLlsPcCMHFpqN34t3Xgvk173IJg09hAxz3YmulsejyEeAZyOzZ7OexJoTWi0cRD37WPKoFwJaCAE67EEoifjXXIOyRuFABIMPuw2mbfBB5cjNnoZs+EOEQa4EC61U5ID4VY4bO6R\/Nhc5zrdfA2w7ONw4bcfoA3lxt0OOMDEHGvVyhtxDIPpjP2m3B\/BnTQErmjjPRY7neC9U2HE0UJKOBEUdix1BQn1dkX4Qe5mPjpGyGTOwDDGRyuZsG0w0SISQzPKSZ7AIG9G8qgjQACXCHDfgTeYqSHQnimYaZj7wiHAfY0OAQJ4NE\/XKs50Mk5Ic4DUXenTp2EfnIiP5Q2lEcloBKIHQko4MTOu4hqT3B5ZtLm0kzbML9Jw0Y8cfYWcD3mLi82\/TFZ4VDAngwmMFyi2cxHO2E\/B1MQG\/eYhSgfCgEm1A3IwI+mxH4M2gughncWDgqcDeI+MlytcQygn2hflFFSCagE4kcCCjjx865MTyP5wTUq\/A4NF3kCFoAJLrq4H3MTAG2h4ZCOyQyNBIABhAAHrldh4sfdedGiRUJZNvspFwqhRWFGQ6uy\/DgJ4BoMyHDAEQBif4gbBjiICvDhzWX5NVQJqATiRwIKOPHzrnLUU0xfeD5hhnJXQDogw34Mtziz\/8KZGLQNNuRxS7b8uCajEeEKDTjgmcb5GMxs7MEATuRxdT1gYcsR0g4aEc9e4naBpKQk4Xdg3P3jgGNSUpIALvQR7zSu44ffW4fGVQIqgfiRgAJO\/LyrHPWU61A4k4K2YCvAE4xLLQEbrlDhehl++IwDh3h8cQYEAOLyS8ow4eOOTBwthzSuxEHTwLmAOtj0Z0+IQ5rkAzTUz08dYHojn3Q3sScEkLBn07lzZ5NFOQ5zAnDcVMBVNSZDP1QC2UpAGWJdAgo4sf6GctA\/AIUDg2yyswfCoUoAhzjVNWzYUDjjwl1eXPuCBoNbMr8QyZ4ONwlgQuMHwOCHOAnPzQHsoxDHm4qzM5x9wazGZj5gRR71wIerL9fqc8sxAObWYuCD0JDoB3eG0S7aE9frvPXWWwJQ4QUHn5JKQCUQ\/xJQwIn\/d5hpBByMPPvss4WfIGbCZvLnIk08wdBS+Ill9ko490JhTGloGgARBypxCAh02zMaDHs6lGEPh\/0cNChAgxsASEerIY3zMly3j4cbP4OM9gToweMmtCduMLBOCrSNuQ4Qc\/Pps0pAJRD\/ElDAybt36FvLmLi40JL7yQAAAAfzFOc9MFdx9sYChO0EXmbswWAyw+sMl2TMWbgtW55QQjQj+DDBAUpQv379BACzezLkewlQ4sAjoAYIefM1rhJQCcS\/BBRw4v8dZhoBBwcxkyUlJaX\/oia\/scJNzWgfaDm33nqrcA+ZdQ7AlMYhT7QfQIfyAAQmrkwNHE\/gDA43G2P+wtPNmsySkpIEM9pxNgFAuO2Zq2vQXmy6hioBlUD+koACToK+bzQGAISfJ8asxQY\/52jwQEO7wd2YX8589tlnhTMueIoRYl7j8ksrFs7VYPKyYGLTMb1xlQy3HVMP5jJAh594xj3a6xmHppOUlCTs6WBes\/VoqBIIKAFNTEgJKOAkyGtlv+SDDz4QNAkcBnAnRqvBKQBNBa2GTX1cmNGA0FzY3OegJya2e+65RwAP9mPsPg2i4VJJnAesJsTeEDcQoCFxkSfaEDcEsPEPmCQlJQmABR\/nZqgDsMK0xx1oOCfgQk26kkpAJZC\/JKCAE+fvm8kcLYXfqcF0xR1kaBDdunUTHAO++OILYV8FYMBsNnnyZOHaGEAE4GHPhHM4gBIHPL3i4HAohy7RfMjjfjO8yKgTjQnNhXpwj05KOmbCA\/CWL19unBYAOfaU6BMaEe7OaF0AIPUpqQRUAvlHAgo4EXnXeVcJQMI5Fjbc0VI49c+kbj3O0HI4Z4NWwaFN9mbYwMfMVqNGjWw7DohxewDu1bg+4\/WGOzRmM4DHVoAJj1sLABO0IvoC8NAW5jzMcoS7d++WggULCg4JtqyGKgGVQP6QgAJOHL5nJvUhQ4YIZip+GZKDmj\/99JNwaJJNfIAgOTlZACPy8DhDoyAOgKBp4NK8evVqM3ouxgQc2IcxCcc\/0EpuueUWwcUZ0xzne3AUAMQwp3GYE57j7IK2BB\/aEqYzwI3LQdF+2DfCLZvfzsHl2bpk27IaqgRUAokvAQWcOHzHeIBxiSUeZWgWAAoTPPsxTOj8giYmMO4jAzA4tImpjV\/G5Geh2WPBHMbeDYQ7NOd02NNh7weRAGq4M6OJACKADPeecakmJjTMZAAcBzbhhzDhYZbjRmlADw0KIKMshzq5TYBf4cRhAX6l\/CEBHaVKwEpAAcdKIoZDJnZMVJiq6CYmMvZO0DbY\/AdwunbtKrg9s5djNYikpCThhD8b\/hysxCXaahaU5XobwAlHAsxk3ERwxx130IRxIMD0xXkeEgAwDoc2aNBA0GyIc+8a96ThkQYPBOjh+sx+ERoUnmtoONz8fPvttwu\/\/wJgwaukElAJ5C8JKODEwfvGAw1zVK9evaR58+bCRL5+\/XpBg6D7p59+uqBR4AaNhxlaCoc+Z8yYITgNYBKDz03woemgybCfgxZiD4diJkN7wvyG95kth4mMvRu0HJwVcAjAZIdmBChaPnfIng+\/d4PzAWY1d54+qwRUAvlLAgo43vcdI3FAw07iAAaTP6YqfhwNTYebk9nMx2yGuzG\/IYOm8eSTTwr3nKGdYLrCmYBJP9CwABnMZXbPBTMZpjkABQCjfc7h2LJczMlv6ABG7PegxVA\/+0FoXJZPQ5WASkAlEEgCCjiBpJLHaR06dBC0B\/ZQAB426Ldu3SqEAA\/mMSZ4tAxcnNFWABf2Yho1aiSAETdEBwMaOzz2XNCAcHHGoQAzGea4xo0bCwdEcTx4\/PHHBQ813Khpj8OhXAaK1xv7P9z4TPu2Tg1VAioBlUAwCSjgBJNMHqaz38EhTg5i4uUF6HCCv1KlSoI2Aeh07NjR7NlYsxqb9RzAxDyGa3QwsMFcxrkaXJzZs0HLYU8IAMFtGqBDY+KXOPlpAfZcEAV7Q+QBaPzkM3Vw5xp5SvlGAjpQlUCuJKCAkyvx+VeYzXfuKMN8BeigRaBRcI0MZjO0DMxf7N+E0gvMY7hM4zXWpk0bwXuNeFJSkuB0YN2mMZPhUYZHGmd5cEoA3PipATQsftmTPSQ0rFDaVR6VgEpAJWAloIBjJRGDId5dAwcOFFygAQm8u7gyhs13QIeDlJjBQuk6\/JzbYc+FK2i4uBNzHF5suE3\/+OOPwm3SeKDxEwEc2Lz66qsFLYh22d\/BTAfwhdKe8qgEVAIqAa8EEhpwvIONxzgaxiuvvCI4CEDstzAOQIf9FfKJByJMcWhEeKJhSmPDH+AgHXMdezQtWrQQzu6wN4MHGgCEqQythzM44f48QaB+aJpKQCWgEkACCjhIIcYJLQYHAvZl2FvBPJZdl9nbwR357rvvFn6Vk3IQGtLQoUONSzX5mOU4vIkHGm7U5OMggAs03mtZAVp2fdB8lYBKQCXgloACjlsaMfyM9xhOATgEhLJ\/wj7LX3\/9JbVq1TLebezDACh9+vSRw4cPCw4BaDvsBeEIwDkfDoICbgsXLoxhSWjXIiMBrUUlEH0JKOBEX+a+tMjVNLhG42jAvguNYHbjKhv2aogDKtxGgKcbeVx1U7RoUcHrjbM9aWlp4v15AsopqQRUAiqBSEhAAScSUoyBOjiDw94M+zF4n\/HMtTQcFuUQJ10EXIgDQjgQoOVwszSa0\/333y\/89AB8SioBlYBKwA8JxAvg+DH2uK6TQ5jcCMC9ZQyEGwO4mgYTGYc20WK4Nw0PM+s6zSHPI0eOCGa1wYMHC4dJ2RuChzqUVAIqAZWAnxJQwPFTuj7WzZkcLs7ksk2uu6GpVatWEcg777xj3JnvvfdeYy7DrZoM3KhxEODQJudwCDGnkaekElAJqAT8loACjt8S9ql+gOLRRx+V2bNnC95kmMfsZj9ebAMGDDCgw\/4NGg8HO+kK5bj1mWttiCslgAR0CCqBOJGAAk6cvKhA3cQUhtfaV199Ja1atRIOdAIomNDQZgAdXKHZz7FaTqB6NE0loBJQCURDAgo40ZCyj20AOjgJcFCTnzFAu+FONBwDAB1MbhA3CfjYDa1aJaASUAlkK4E8AJxs+6QMOZAAtxFwFc6JJ54oZcuWFUCHanAcgHhWUgmoBFQCeSkBBZy8lH6E2+bCT4CH38Phx9UiXL1WpxJQCagEciUBBZxciS\/2Ck+YMEG4lgZTW+z1TnuUnQQ0XyWQyBJQwEnkt6tjUwmoBFQCMSQBBZwYehnaFZWASkAlkMgSyB3gJLJkdGwqAZWASkAlEFEJKOBEVJxamUpAJaASUAkEk4ACTjDJaLpKIHcS0NIqAZWARwIKOB6BaFQloBJQCagE\/JGAAo4\/ctVaVQIqAZWASsAjgXTA8aRrVCWgEshCAty0PWvWLAlG5GdRPFdZ1E27hNwo8cknn8ioUaNCrvOGG26Q999\/P\/02ipALBmDkB\/umT58u1BkgO0MS\/aXfbqK8mwmeUOtzl9Pn+JCAAk58vCftZYxKYPTo0dK4ceMMxITJz0B4J1M\/hsCt3+3atZPbbrst5OpbtGghycnJIfPnltGCIj\/0N3DgwHRZ2WcAE57ctqPlY18CCjix\/460h3kugfA68MYbb8j69evl1FNPjYgWEV7rscfND\/6VKlVKevToYW7BsD3kRoyhQ4dKhQoVpHPnzjZZwwSWgAJOAr9cHVreSACtIzU1VZhkBwZSpQAABc1JREFUK1asKGg6rOIxY2FOQgOyJijySLMUyDTm5qEsQGZHhmZA3d5y7jLUTdzy1qlTR\/iNJLQzTFjUZfPgtWTzyLdEOzafn8Xgpy9sXqCQcdaqVUt++OEHmTNnTiYW7vx79913hZvNM2UeT6Dvtk1CZEC9x7MNqCMD8izRT5tPSNzmEcLPmMlTip4EFHCiJ2ttKZ9IgImMX2Tlt4j4yW+GzQSflpZmzEnNmjUzK30mQcxx1rTUtWtXAwSkUwbi2c2DRnDeeeeRFZS8ZWz9aBGY35YtW2Y0MMx+\/NR4w4YNZfjw4aY+0mgPMOLZgg5jYpJmHPQTHu7ty64vlSpVMua7devWmfq9H4DzW2+9JVOmTPFmmThgU69ePbFt0u7KlSvl7rvvFvpNv1566SXDS3\/Jh5d+UpYM5EGcdPLhIx3Ni1ApdxIIp7QCTjjSUl6VQAgSYGJngmPVzoRKEcBm8uTJPBpihc7Kn9U2piUS0QCYxNFAmOgD8cA7ZswY2AOSLQMPvDAR0g6aERM0aW5q27atAYUPP\/xQbH8BIoCJH\/ZjYue3lhgT\/aOflIcHbYPnYFStWjVh7Js2bQrGEjSddgEbr3aEHNmDatCggaBBokn+\/vvv6X2nf1deeaX07NnTaD+APyZO0mmMMQK84ex7UU4p9xJQwMm9DLWGfCwBVstM5m5iFY1WwYRsRcOku2rVKhuVunXrmucFCxaY0H7MnTtXMMcxUaMdkO7lYfKmPvK8ZMvA485j8mWSZbJ1pwNAANHWrVsF85Y7b\/78+QaIatasKfSHftE\/N08wzcXNk9NnAMICB3WgqSDnbt26mX6RBg9ggtaIiQ+QIt0S4wWMAHHAEUC2eRpGXwIKONGXubaYlxKIcNuYngAYNzH5oVVk1xSrdCZPJlFLKSkpwoqcskzyhF4CuIIBTrAy3jq8cbQXxmL7QQiYWr4qVarYxwwhwBasLzACSIzTAiFp4RBmMfoCoREC5JC7TTQV+o7ckB+8bvABbClDu1beCj5II\/qkgBN9mWuLKgEjATQGu6\/gBiyemSSZrA2j5wONg0nck5yrKOYz2vWSBc8NGzYErB8gyaovaESMMysgRHNxA4RtCG2E\/gAOhLYvNt8dok3CAwEu9Klv375mnwc+FgCUJx+ZA1hdunQJ6fwQ5ZUiIwEFnMjIUWtRCYQlAcxkTIrsQ7gLMskywbKHg\/ZAnjW\/8QxlNclTr+UhtER91Ev9No3QmpzQcLzmKLQLCwSAHxqEt79ZAQn1W5MXezHe+smnP2gumMXgJc2SHSdt2zRC5IHseA5EgAtaDjyAs5eHdtiLIp82vPn5OO770BVwfBexNqASyCwBJsWVK1cKhyGZdOFgP+XGG28U9lMmTZpkPNmYOFmVWx4mbTby4Q9Egeq1ZWiPfLQVNtrZcKeOsWPHEphzMvSBCO3Rrt2wR4NAC6Jt6nPz8JwV4Q2Gx96AAQMyaBS0gZaBtjFs2LBMVQC45NWvXz89jzL0yybQF0ARLcmmMQa7LwWQ4V0HkW55qBPNCw3MpmnovwQUcPyXsbagEggoAfYeABS7r8A+BJOge3Mf05qbhz2KxYsXG8+vgJU6id56KQNwkO5kC1oQq3vS0WJY8Xfq1IksoQ+2PTzdaN9kOB+UZwKnHDyAxcKFC52crP9Hi2JMlLFjdT\/jGEAfvLUAjriBowHBD+EOTRpyAjQo17t3b+NOTj7EGKire\/fu8t133wkhcdLJh9DoKEd58pSiIwEFnOjIWVvxQQJ5WSUrflbahNn1g0k72KRKHvVYYlL31uflefDBB4X9CNq2k7m3nLcMcVsvEznladOm23pIs0T9towNacfmU4ftC3VanmAhbdmyNiTNzU+b1GvrIyRu+ZEjaYT0hbKABnHLQwjAMSbyCYmTbgl+ypGvFD0JKOBET9bakkpAJaASyNcSUMDJ169fB68SUAkkpgRic1QKOLH5XrRXKgGVgEog4STw\/wAAAP\/\/fO6QxAAAAAZJREFUAwAdIpNUGbI6lgAAAABJRU5ErkJggg==","height":164,"width":272}}
%---
%[output:63f70285]
%   data: {"dataType":"text","outputData":{"text":"Test predictions saved to results\/yfitH2.mat. Do not change any settings now.\n","truncated":false}}
%---
