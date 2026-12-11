%% H2 training-progress plot (rerun of the final settings, for the figure only)
% Does not use the test set and does not overwrite netH2.mat or yfitH2.mat.
% Run in a fresh MATLAB session, from the scripts folder.
rng(311);
root = fileparts(pwd);
res  = fullfile(root, "results");
load(fullfile(res, "phase2_data.mat"), "XTrain", "XVal", "YTrain", "YVal");
classNames = categories(YTrain);

layers = [
    sequenceInputLayer(9, Normalization="zscore")
    lstmLayer(100, OutputMode="last")
    dropoutLayer(0.2)
    fullyConnectedLayer(numel(classNames))
    softmaxLayer];
net = dlnetwork(layers);
minibatchpredict(net, XTrain(1:2));   % same step as p4c_H2.m

options = trainingOptions("adam", ...
    InitialLearnRate=1e-3, MiniBatchSize=64, MaxEpochs=30, ...
    Shuffle="every-epoch", ...
    ValidationData={XVal, YVal}, ValidationFrequency=50, ...
    OutputNetwork="best-validation", Metrics="accuracy", ...
    ExecutionEnvironment="cpu", Plots="training-progress", Verbose=false);
[net, info] = trainnet(XTrain, YTrain, net, "crossentropy", options);
save(fullfile(res, "infoH2_rerun.mat"), "info");

figure(Position=[100 100 2500 2000]);
tl = tiledlayout(2, 1, TileSpacing="compact", Padding="compact");
nexttile; plot(info.TrainingHistory.Iteration, info.TrainingHistory.Loss, LineWidth=1.5); hold on
plot(info.ValidationHistory.Iteration, info.ValidationHistory.Loss, "o-");
xlabel("Iteration", FontSize=24); ylabel("Loss", FontSize=24); legend("Training", "Validation", FontSize=18); grid on
set(gca, "FontSize", 20)
nexttile; plot(info.TrainingHistory.Iteration, info.TrainingHistory.Accuracy, LineWidth=1.5); hold on
plot(info.ValidationHistory.Iteration, info.ValidationHistory.Accuracy, "o-");
xlabel("Iteration", FontSize=24); ylabel("Accuracy (%)", FontSize=24); legend("Training", "Validation", FontSize=18); grid on
set(gca, "FontSize", 20)
title(tl, "Model H2 (LSTM): training progress", FontSize=28)
exportgraphics(gcf, fullfile(res, "H2_training_progress.png"), Resolution=600);

yVal = scores2label(minibatchpredict(net, XVal), classNames);
fprintf("Rerun validation accuracy: %.2f%% (original run: 96.62%%)\n", 100*mean(yVal == YVal));
