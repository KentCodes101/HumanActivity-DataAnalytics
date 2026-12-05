%% CpE-IPC 311 Final Project - Phase 2: SCRUB
% Owner: Role 2 (Data Engineer). Reviewer: Role 4 (Classical ML Modeler).
% Requires results/phase1_import.mat from p1_obtain.m.
% Produces: results/split.mat, results/phase2_data.mat, results/window_counts.csv

clear; clc;
rng(311);                                   % persistent rule: repeatable randomness

here = fileparts(mfilename("fullpath"));
if isempty(here), here = pwd; end
if strcmpi(string(here).split(filesep).last, "scripts")
    root = fileparts(here);
else
    root = here;
end
load(fullfile(root, "results", "phase1_import.mat"));   % X_*, Y_*, subject_*, signals_*, activityNames

%% 1. Check the data
% 1a. No missing values in features, raw signals, labels, or subject IDs
assert(~any(isnan(X_train), "all") && ~any(isnan(X_test), "all"),             "Missing values in features.");
assert(~any(isnan(signals_train), "all") && ~any(isnan(signals_test), "all"), "Missing values in raw signals.");
assert(~any(isundefined(Y_train)) && ~any(isundefined(Y_test)),               "Missing labels.");
assert(~any(isnan(subject_train)) && ~any(isnan(subject_test)),               "Missing subject IDs.");

% 1b. Feature file, label file, subject file, and raw-signal files have the same number of rows
rows = table(["train"; "test"], ...
    [size(X_train,1); size(X_test,1)], ...
    [numel(Y_train); numel(Y_test)], ...
    [numel(subject_train); numel(subject_test)], ...
    [size(signals_train,1); size(signals_test,1)], ...
    VariableNames=["Set" "Features" "Labels" "Subjects" "RawSignals"]);
disp(rows);
assert(all(rows.Features == rows.Labels & rows.Labels == rows.Subjects & rows.Subjects == rows.RawSignals), ...
       "Row counts differ between files.");
assert(size(signals_train,2) == 128 && size(signals_train,3) == 9, "Raw signals must be N x 128 x 9.");

% 1c. Windows per activity (provider train and test folders)
countsFolder = table(categories(Y_train), countcats(Y_train), countcats(Y_test), ...
    VariableNames=["Activity" "TrainFolder" "TestFolder"]);
disp(countsFolder);

%% 2. Keep the official test set (9 subjects)
testSubjects = unique(subject_test);
assert(numel(testSubjects) == 9, "Expected 9 test subjects.");

%% 3. Split the 21 training subjects: 17 train, 4 validation (random, seeded)
allTrainSubjects = unique(subject_train);
assert(numel(allTrainSubjects) == 21, "Expected 21 training-folder subjects.");
assert(isempty(intersect(allTrainSubjects, testSubjects)), "Test subjects leaked into the train folder.");

p = randperm(numel(allTrainSubjects));                  % uses rng(311) set at the top
trainSubjects = sort(allTrainSubjects(p(1:17)));
valSubjects   = sort(allTrainSubjects(p(18:21)));
assert(isempty(intersect(trainSubjects, valSubjects)),  "Subject appears in training and validation.");
assert(numel(trainSubjects) == 17 && numel(valSubjects) == 4, "Wrong split sizes.");

save(fullfile(root, "results", "split.mat"), "trainSubjects", "valSubjects", "testSubjects");
fprintf("Training subjects (17): %s\nValidation subjects (4): %s\nTest subjects (9): %s\n", ...
        mat2str(trainSubjects'), mat2str(valSubjects'), mat2str(testSubjects'));

%% 4. Arrange the raw signals (128 x 9 per window, time steps as rows)
idxTrain = find(ismember(subject_train, trainSubjects));   % rows of the provider train folder
idxVal   = find(ismember(subject_train, valSubjects));
assert(numel(idxTrain) + numel(idxVal) == size(X_train,1), "Some training windows were not assigned.");

toCells = @(S, idx) arrayfun(@(i) squeeze(S(i,:,:)), idx, UniformOutput=false);   % each cell: 128 x 9
XTrain = toCells(signals_train, idxTrain);
XVal   = toCells(signals_train, idxVal);
XTest  = toCells(signals_test, (1:size(signals_test,1))');

% Labels as categorical column vectors (same category order in every set)
YTrain = Y_train(idxTrain);   YVal = Y_train(idxVal);   YTest = Y_test;
YTrain = YTrain(:); YVal = YVal(:); YTest = YTest(:);

% Cell column vectors, correct window size, aligned with labels
for c = {XTrain, XVal, XTest}
    assert(iscolumn(c{1}) && isequal(size(c{1}{1}), [128 9]), "Sequences must be 128 x 9.");
end
assert(numel(XTrain) == numel(YTrain) && numel(XVal) == numel(YVal) && numel(XTest) == numel(YTest), ...
       "Sequences and labels are misaligned.");

% Subject IDs per window in each set (needed for per-subject analysis in Phase 5)
subjTrain = subject_train(idxTrain);  subjVal = subject_train(idxVal);  subjTest = subject_test(:);

save(fullfile(root, "results", "phase2_data.mat"), ...
     "XTrain", "XVal", "XTest", "YTrain", "YVal", "YTest", ...
     "idxTrain", "idxVal", "subjTrain", "subjVal", "subjTest", "-v7.3");
% For H1: X_train(idxTrain,:) / X_train(idxVal,:) / X_test give the 561-feature sets
% with the same window order as the raw-signal cell arrays.

%% 5. Document every Scrub decision
counts = table(categories(YTrain), countcats(YTrain), countcats(YVal), countcats(YTest), ...
    VariableNames=["Activity" "Train" "Validation" "Test"]);
counts.Total = counts.Train + counts.Validation + counts.Test;
totals = table("TOTAL", sum(counts.Train), sum(counts.Validation), sum(counts.Test), sum(counts.Total), ...
    VariableNames=counts.Properties.VariableNames);
counts = [counts; totals];
disp(counts);
writetable(counts, fullfile(root, "results", "window_counts.csv"));

decisions = [ ...
    "Missing values: none found in features, raw signals, labels, or subject IDs."
    "Row counts: features, labels, subjects, and raw signals match in train and test folders."
    "Test set: provider's test folder, 9 subjects, " + numel(YTest) + " windows, used once per model."
    "Split: 17 training and 4 validation subjects drawn from the 21 provider training subjects with rng(311) and randperm."
    "Training subjects: " + mat2str(trainSubjects')
    "Validation subjects: " + mat2str(valSubjects')
    "Raw signals: each window is 128 x 9 (rows = time steps, columns = channels); stored in cell arrays XTrain, XVal, XTest."
    "Labels: categorical column vectors YTrain, YVal, YTest."
    "Saved: results/split.mat, results/phase2_data.mat, results/window_counts.csv."];
writelines(decisions, fullfile(root, "results", "scrub_decisions.txt"));
disp(decisions);

% Known limitation (state in the report): consecutive windows overlap by 50%, so a random
% window split would put nearly identical windows in training and validation. All 30 subjects
% were young adults performing scripted activities with the phone in a fixed position.
% Checkpoint reached: window-count table, saved split.mat, raw-signal cell arrays.
