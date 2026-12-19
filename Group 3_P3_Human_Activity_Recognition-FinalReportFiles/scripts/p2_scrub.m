%[text] # CpE-IPC 311 Final Project - Phase 2: SCRUB
%[text] Owner: Role 2 (Data Engineer). Reviewer: Role 4 (Classical ML Modeler).
%[text] Requires data/phase1\_data.mat from the Phase 1 live script.
rng(311);                                   % persistent rule: repeatable randomness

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
if ~isfolder(fullfile(root, "results")), mkdir(fullfile(root, "results")); end
load(fullfile(root, "data", "phase1_data.mat"));   % from the Phase 1 live script
X_train = data.train.X;               X_test = data.test.X;
Y_train = data.train.activity;        Y_test = data.test.activity;
subject_train = data.train.subject;   subject_test = data.test.subject;
signals_train = data.train.raw;       signals_test = data.test.raw;

%%
%[text] ## 1. Check the data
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
disp(rows); %[output:2c3774d1]
assert(all(rows.Features == rows.Labels & rows.Labels == rows.Subjects & rows.Subjects == rows.RawSignals), ...
       "Row counts differ between files.");
assert(size(X_train,2) == 561 && size(X_test,2) == 561 && numel(featureNames) == 561, "Expected 561 features.");
assert(size(signals_train,2) == 128 && size(signals_train,3) == 9, "Raw signals must be N x 128 x 9.");

% 1c. Windows per activity (provider train and test folders)
countsFolder = table(categories(Y_train), countcats(Y_train), countcats(Y_test), ...
    VariableNames=["Activity" "TrainFolder" "TestFolder"]);
disp(countsFolder); %[output:370481ba]

% 1d. Labels and subject IDs match the dataset's own files, row by row
dataDir = fullfile(root, "data", "UCI HAR Dataset");
fid = fopen(fullfile(dataDir, "activity_labels.txt"));
al = textscan(fid, "%d %s"); fclose(fid);
nameByID = strings(6,1);
nameByID(double(al{1})) = lower(strrep(string(al{2}), "_", " "));
for setName = ["train" "test"]
    yFile = readmatrix(fullfile(dataDir, setName, "y_" + setName + ".txt"));
    sFile = readmatrix(fullfile(dataDir, setName, "subject_" + setName + ".txt"));
    if setName == "train", Y = Y_train; subj = subject_train;
    else,                  Y = Y_test;  subj = subject_test;
    end
    assert(isequal(string(Y(:)), nameByID(yFile(:))), "%s: labels do not match activity names.", setName);
    assert(isequal(subj(:), sFile(:)),                "%s: subject IDs differ from file.", setName);
end
disp("PASS: labels match the activity names."); %[output:6b0794bc]

%%
%[text] ## 2. Keep the official test set (9 subjects)
testSubjects = unique(subject_test);
assert(numel(testSubjects) == 9, "Expected 9 test subjects.");

%%
%[text] ## 3. Split the 21 training subjects: 17 train, 4 validation (random, seeded)
allTrainSubjects = unique(subject_train);
assert(numel(allTrainSubjects) == 21, "Expected 21 training-folder subjects.");
assert(isempty(intersect(allTrainSubjects, testSubjects)), "Test subjects leaked into the train folder.");

p = randperm(numel(allTrainSubjects));                  % uses rng(311) set at the top
trainSubjects = sort(allTrainSubjects(p(1:17)));
valSubjects   = sort(allTrainSubjects(p(18:21)));
assert(isempty(intersect(trainSubjects, valSubjects)),  "Subject appears in training and validation.");
assert(numel(trainSubjects) == 17 && numel(valSubjects) == 4, "Wrong split sizes.");

save(fullfile(root, "results", "split.mat"), "trainSubjects", "valSubjects", "testSubjects");
fprintf("Training subjects (17): %s\nValidation subjects (4): %s\nTest subjects (9): %s\n", ... %[output:group:97e21745] %[output:01286928]
        mat2str(trainSubjects'), mat2str(valSubjects'), mat2str(testSubjects')); %[output:group:97e21745] %[output:01286928]

%%
%[text] ## 4. Arrange the raw signals (128 x 9 per window, time steps as rows)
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

%%
%[text] ## 4b. Final objective checks on the three sets
% Every subject appears in only one set
assert(isempty(intersect(subjTrain, subjVal)) && isempty(intersect(subjTrain, subjTest)) && ...
       isempty(intersect(subjVal, subjTest)), "A subject appears in more than one set.");
assert(isequal(unique([subjTrain; subjVal; subjTest]), (1:30)'), "Expected subjects 1..30.");
disp("PASS: every subject appears in only one set."); %[output:6f45dff0]

% Raw signals and features refer to the same windows in the same order.
% Recompute 9 features (one per raw channel group and axis) from the sequences.
assert(isequal(channels, ["total_acc_x" "total_acc_y" "total_acc_z" "body_acc_x" "body_acc_y" ...
       "body_acc_z" "body_gyro_x" "body_gyro_y" "body_gyro_z"]), "Unexpected channel order.");
featCols = [41 42 43, 4 5 6, 124 125 126];   % gravity mean, body acc std, gyro std (X Y Z)
seqSets  = {XTrain, XVal, XTest};
featSets = {X_train(idxTrain,:), X_train(idxVal,:), X_test};
setNames = ["training" "validation" "test"];
for k = 1:3 %[output:group:71585525]
    fromRaw = cell2mat(cellfun(@(w) [mean(w(:,1:3) - w(:,4:6)), std(w(:,4:6)), std(w(:,7:9))], ...
                       seqSets{k}, UniformOutput=false));
    F = featSets{k}(:, featCols);
    assert(isequal(size(fromRaw), size(F)), "%s: window count mismatch.", setNames(k));
    r = zeros(1, 9);
    for j = 1:9
        R = corrcoef(fromRaw(:,j), F(:,j));
        r(j) = R(1,2);
    end
    fprintf("%s: lowest raw-to-feature correlation = %.5f\n", setNames(k), min(r)); %[output:90e01250]
    assert(all(r > 0.99), "%s: raw signals and features may be misaligned.", setNames(k));
end %[output:group:71585525]
disp("PASS: raw signals and features are in the same window order."); %[output:6134ed39]

%%
%[text] ## 5. Document every Scrub decision
counts = table(string(categories(YTrain)), countcats(YTrain), countcats(YVal), countcats(YTest), ...
    VariableNames=["Activity" "Train" "Validation" "Test"]);
counts.Total = counts.Train + counts.Validation + counts.Test;
totals = table("TOTAL", sum(counts.Train), sum(counts.Validation), sum(counts.Test), sum(counts.Total), ...
    VariableNames=counts.Properties.VariableNames);
counts = [counts; totals];
disp(counts); %[output:523bfd13]
writetable(counts, fullfile(root, "results", "window_counts.csv"));

decisions = [ ...
    "Missing values: none found in features, raw signals, labels, or subject IDs."
    "Row counts: features, labels, subjects, and raw signals match in train and test folders."
    "Test set: provider's test folder, 9 subjects, " + numel(YTest) + " windows, used once per model."
    "Split: 17 training and 4 validation subjects drawn from the 21 provider training subjects with rng(311) and randperm."
    "Training subjects: " + mat2str(trainSubjects')
    "Validation subjects: " + mat2str(valSubjects')
    "Raw signals: each window is 128 x 9 (rows = time steps, columns = channels); stored in cell arrays XTrain, XVal, XTest."
    "Labels: categorical column vectors YTrain, YVal, YTest; verified against activity_labels.txt."
    "Checks passed: no subject in two sets; raw signals and features agree in window order (9 features compared)."
    "Saved: results/split.mat, results/phase2_data.mat, results/window_counts.csv."];
writelines(decisions, fullfile(root, "results", "scrub_decisions.txt"));
disp(decisions); %[output:19449ff0]

% Known limitation (state in the report): consecutive windows overlap by 50%, so a random
% window split would put nearly identical windows in training and validation. All 30 subjects
% were young adults performing scripted activities with the phone in a fixed position.
% Checkpoint reached: window-count table, saved split.mat, raw-signal cell arrays.

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
%[output:2c3774d1]
%   data: {"dataType":"text","outputData":{"text":"      <strong>Set<\/strong>      <strong>Features<\/strong>    <strong>Labels<\/strong>    <strong>Subjects<\/strong>    <strong>RawSignals<\/strong>\n    <strong>_______<\/strong>    <strong>________<\/strong>    <strong>______<\/strong>    <strong>________<\/strong>    <strong>__________<\/strong>\n\n    \"train\"      7352       7352       7352         7352   \n    \"test\"       2947       2947       2947         2947   \n\n","truncated":false}}
%---
%[output:370481ba]
%   data: {"dataType":"text","outputData":{"text":"           <strong>Activity<\/strong>           <strong>TrainFolder<\/strong>    <strong>TestFolder<\/strong>\n    <strong>______________________<\/strong>    <strong>___________<\/strong>    <strong>__________<\/strong>\n\n    {'walking'           }       1226           496    \n    {'walking upstairs'  }       1073           471    \n    {'walking downstairs'}        986           420    \n    {'sitting'           }       1286           491    \n    {'standing'          }       1374           532    \n    {'laying'            }       1407           537    \n\n","truncated":false}}
%---
%[output:6b0794bc]
%   data: {"dataType":"text","outputData":{"text":"PASS: labels match the activity names.\n","truncated":false}}
%---
%[output:01286928]
%   data: {"dataType":"text","outputData":{"text":"Training subjects (17): [1 3 6 7 8 11 14 16 17 21 22 25 26 27 28 29 30]\nValidation subjects (4): [5 15 19 23]\nTest subjects (9): [2 4 9 10 12 13 18 20 24]\n","truncated":false}}
%---
%[output:6f45dff0]
%   data: {"dataType":"text","outputData":{"text":"PASS: every subject appears in only one set.\n","truncated":false}}
%---
%[output:90e01250]
%   data: {"dataType":"text","outputData":{"text":"training: lowest raw-to-feature correlation = 1.00000\nvalidation: lowest raw-to-feature correlation = 1.00000\ntest: lowest raw-to-feature correlation = 1.00000\n","truncated":false}}
%---
%[output:6134ed39]
%   data: {"dataType":"text","outputData":{"text":"PASS: raw signals and features are in the same window order.\n","truncated":false}}
%---
%[output:523bfd13]
%   data: {"dataType":"text","outputData":{"text":"          <strong>Activity<\/strong>          <strong>Train<\/strong>    <strong>Validation<\/strong>    <strong>Test<\/strong>    <strong>Total<\/strong>\n    <strong>____________________<\/strong>    <strong>_____<\/strong>    <strong>__________<\/strong>    <strong>____<\/strong>    <strong>_____<\/strong>\n\n    \"walking\"               1005         221        496     1722\n    \"walking upstairs\"       887         186        471     1544\n    \"walking downstairs\"     804         182        420     1406\n    \"sitting\"               1042         244        491     1777\n    \"standing\"              1124         250        532     1906\n    \"laying\"                1128         279        537     1944\n    \"TOTAL\"                 5990        1362       2947    10299\n\n","truncated":false}}
%---
%[output:19449ff0]
%   data: {"dataType":"text","outputData":{"text":"    \"Missing values: none found in features, raw signals, labels, or subject IDs.\"\n    \"Row counts: features, labels, subjects, and raw signals match in train and test folders.\"\n    \"Test set: provider's test folder, 9 subjects, 2947 windows, used once per model.\"\n    \"Split: 17 training and 4 validation subjects drawn from the 21 provider training subjects with rng(311) and randperm.\"\n    \"Training subjects: [1 3 6 7 8 11 14 16 17 21 22 25 26 27 28 29 30]\"\n    \"Validation subjects: [5 15 19 23]\"\n    \"Raw signals: each window is 128 x 9 (rows = time steps, columns = channels); stored in cell arrays XTrain, XVal, XTest.\"\n    \"Labels: categorical column vectors YTrain, YVal, YTest; verified against activity_labels.txt.\"\n    \"Checks passed: no subject in two sets; raw signals and features agree in window order (9 features compared).\"\n    \"Saved: results\/split.mat, results\/phase2_data.mat, results\/window_counts.csv.\"\n\n","truncated":false}}
%---
