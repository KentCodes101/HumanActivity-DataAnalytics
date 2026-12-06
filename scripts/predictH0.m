function yhat = predictH0(inputTable)
%PREDICTH0 Predict activities with the finalized H0 simple-statistics model.
%   yhat = predictH0(inputTable) expects the 18 mean/std columns produced by
%   p3_explore(final).m and returns one categorical prediction per window.

arguments
    inputTable table
end

root = fileparts(fileparts(mfilename("fullpath")));
model = load(fullfile(root, "results", "modelH0.mat"), ...
    "trainedModel", "predictorNames");
yhat = predict(model.trainedModel, inputTable(:, model.predictorNames));
end
