%% CpE-IPC 311 Final Project - Phase 1: OBTAIN
% Human Activity Recognition from Smartphone Sensors
% Owner: Role 2 (Data Engineer). Reviewer: Role 4 (Classical ML Modeler).
% Run from CPE311_Project/scripts/ (or from the project root).

clear; clc;
rng(311);                                   % persistent rule: repeatable randomness

%% 1. Project folder layout (Step 3)
here = fileparts(mfilename("fullpath"));
if isempty(here), here = pwd; end
if strcmpi(string(here).split(filesep).last, "scripts")
    root = fileparts(here);
else
    root = here;
end
for d = ["data" "scripts" "results" "report"]
    if ~isfolder(fullfile(root, d)), mkdir(fullfile(root, d)); end
end
dataDir = fullfile(root, "data", "UCI HAR Dataset");

%% 2. Download from the official source (Step 1)
% Source: https://archive.ics.uci.edu/dataset/240
% If the automatic download fails, download the zip by hand from the link
% above, extract it, extract the inner "UCI HAR Dataset.zip" too, and place
% the folder "UCI HAR Dataset" inside data/.
sourceURL = "https://archive.ics.uci.edu/dataset/240";
zipURL    = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip";
if ~isfolder(dataDir)
    try
        outer = fullfile(root, "data", "har_download.zip");
        websave(outer, zipURL);
        unzip(outer, fullfile(root, "data"));
        inner = fullfile(root, "data", "UCI HAR Dataset.zip");   % archive inside the archive
        if isfile(inner), unzip(inner, fullfile(root, "data")); end
    catch err
        error("Automatic download failed (%s). Download manually from %s and " + ...
              "place 'UCI HAR Dataset' inside data/.", err.message, sourceURL);
    end
end
assert(isfolder(dataDir), "Folder not found: %s", dataDir);
% Note the download date for the dataset record. Keep the date of the first
% real download if teammates must report one common date.
downloadDate = string(datetime("today", Format="MMMM d, yyyy"));

%% 3. Identify the files (Step 2)
% Activity names (activity_labels.txt: "1 WALKING", ...) -> readable names
fid = fopen(fullfile(dataDir, "activity_labels.txt"));
al = textscan(fid, "%d %s"); fclose(fid);
activityNames = lower(strrep(string(al{2}), "_", " "));   % e.g. "walking upstairs"
activityIDs   = double(al{1});

% Feature names (features.txt: "1 tBodyAcc-mean()-X", ...). Names repeat,
% so make them valid and unique for later use as table variable names.
fid = fopen(fullfile(dataDir, "features.txt"));
fn = textscan(fid, "%d %s"); fclose(fid);
featureNames = matlab.lang.makeUnique(matlab.lang.makeValidName(string(fn{2})));
assert(numel(featureNames) == 561, "Expected 561 feature names.");

% The 9 raw channels, in a fixed order used for all later phases
channels = ["total_acc_x" "total_acc_y" "total_acc_z" ...
            "body_acc_x"  "body_acc_y"  "body_acc_z" ...
            "body_gyro_x" "body_gyro_y" "body_gyro_z"];

%% 4. Import with readmatrix (Step 4)
S = struct();
for split = ["train" "test"]
    sd = fullfile(dataDir, split);
    S.(split).X       = readmatrix(fullfile(sd, "X_" + split + ".txt"));            % N x 561
    yNum              = readmatrix(fullfile(sd, "y_" + split + ".txt"));            % N x 1 (1..6)
    S.(split).subject = readmatrix(fullfile(sd, "subject_" + split + ".txt"));      % N x 1 (1..30)
    S.(split).Y       = categorical(yNum, activityIDs, activityNames);              % categorical labels

    N = size(S.(split).X, 1);
    S.(split).signals = zeros(N, 128, 9);                                           % N x 128 x 9
    for c = 1:9
        f = fullfile(sd, "Inertial Signals", channels(c) + "_" + split + ".txt");
        S.(split).signals(:, :, c) = readmatrix(f);                                 % one row of 128 per window
    end
end

%% 5. Sanity checks (formal Scrub checks come in Phase 2)
for split = ["train" "test"]
    s = S.(split);
    N = size(s.X, 1);
    assert(size(s.X, 2) == 561,                       "%s: expected 561 features", split);
    assert(numel(s.Y) == N && numel(s.subject) == N,  "%s: label/subject row mismatch", split);
    assert(size(s.signals, 1) == N && size(s.signals, 2) == 128 && size(s.signals, 3) == 9, ...
           "%s: raw signal size mismatch", split);
    assert(~any(isundefined(s.Y)),                    "%s: undefined labels", split);
end

nTrain = size(S.train.X, 1);   nTest = size(S.test.X, 1);
subjTrain = unique(S.train.subject);   subjTest = unique(S.test.subject);
assert(isempty(intersect(subjTrain, subjTest)), "Train and test folders share subjects.");
fprintf("train: %d windows, %d subjects | test: %d windows, %d subjects | total: %d\n", ...
        nTrain, numel(subjTrain), nTest, numel(subjTest), nTrain + nTest);
% Expected from the dataset: 7352 + 2947 = 10299 windows; 21 + 9 = 30 subjects.

%% 6. Dataset record (Step 5) - paste into the first subsection of the report
rec = struct();
rec.Source         = sourceURL;
rec.DownloadDate   = downloadDate;
rec.License        = "Creative Commons Attribution 4.0 International (CC BY 4.0), " + ...
                     "as stated on the UCI page. Re-check the wording on the page on your download date.";
rec.FilesUsed      = "X_train/test.txt, y_*.txt, subject_*.txt, 9 Inertial Signals files per set, " + ...
                     "activity_labels.txt, features.txt";
rec.TrainWindows   = nTrain;
rec.TrainSubjects  = numel(subjTrain);
rec.TestWindows    = nTest;
rec.TestSubjects   = numel(subjTest);
rec.MATLABVersion  = string(version);
rec.MATLABRelease  = string(version("-release"));

recTable = table(fieldnames(rec), string(struct2cell(rec)), ...
                 VariableNames=["Item" "Value"]);
disp(recTable);
writetable(recTable, fullfile(root, "results", "dataset_record.csv"));

%% 7. Save the imported data for every later script
X_train = S.train.X;  Y_train = S.train.Y;  subject_train = S.train.subject;  signals_train = S.train.signals;
X_test  = S.test.X;   Y_test  = S.test.Y;   subject_test  = S.test.subject;   signals_test  = S.test.signals;
save(fullfile(root, "results", "phase1_import.mat"), ...
     "X_train", "Y_train", "subject_train", "signals_train", ...
     "X_test",  "Y_test",  "subject_test",  "signals_test", ...
     "featureNames", "activityNames", "channels", "rec", "-v7.3");
fprintf("Saved results/phase1_import.mat and results/dataset_record.csv\n");
% Do NOT submit data/ or large result files (the dataset and netH2.mat).
% Checkpoint reached: feature matrices, raw signals, labels, subject numbers, dataset record.
