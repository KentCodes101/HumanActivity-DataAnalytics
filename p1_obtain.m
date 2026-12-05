%% Phase 1: Obtain - Human Activity Recognition from Smartphone Sensors
% *CpE-IPC 311 Final Project, Group 3.* Role 2 (Data Engineer) owns this file. Role 4 (Classical ML Modeler) reviews it.
%
% *Purpose.* Download the UCI HAR dataset, import it, and save it so every later script
% can load it without manual editing. All roles must use the same dataset version.
%
% *Inputs.* None. The script downloads the data itself, or uses the folder |data/UCI HAR Dataset| if it already exists.
%
% *Outputs (all in |results/|).*
%
% * |phase1_import.mat|: features, labels, subject IDs, raw signals, names, dataset record.
% * |dataset_record.csv|: the dataset record to paste into the first report subsection.
%
% *Handoff.* Due end of Fri, Dec 4, to all roles. Role 2 then continues with |p2_scrub.m|.
%
% *How to run.* Open MATLAB R2024a or later, set the Current Folder to |CPE311_Project/scripts|
% (or to |CPE311_Project|), and press Run. Do not run it from another folder.
%
% *Reading the variables later.* In every array below, row |i| is the same window in
% |X_*|, |Y_*|, |subject_*|, and |signals_*|. Never sort or shuffle one without the others.

clear; clc;
rng(311);   % Persistent rule: first line of every script, so random choices repeat.

%% 1. Project folder layout
% The required layout is |CPE311_Project/| containing |data/|, |scripts/|, |results/|, and |report/|.
% The code finds the project root from the Current Folder and creates any missing folder.
% It never deletes anything.

root = pwd;
[~, thisFolder] = fileparts(root);
if thisFolder == "scripts"
    root = fileparts(root);          % running from scripts/, so go up one level
end
for d = ["data" "scripts" "results" "report"]
    if ~isfolder(fullfile(root, d)), mkdir(fullfile(root, d)); end
end
fprintf("Project root: %s\n", root);
dataDir = fullfile(root, "data", "UCI HAR Dataset");

%% 2. Download from the official source
% Source: |https://archive.ics.uci.edu/dataset/240| (58.2 MB).
% The downloaded archive contains a second archive, |UCI HAR Dataset.zip|, which must also
% be extracted. This gives the folder |UCI HAR Dataset|.
%
% *If the automatic download fails* (no internet, blocked network, changed link): download the zip
% manually from the source link, extract both archives, and place the folder |UCI HAR Dataset|
% inside |data/|. Then run the script again.

sourceURL = "https://archive.ics.uci.edu/dataset/240";
zipURL    = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip";

if ~isfolder(dataDir)
    try
        outer = fullfile(root, "data", "har_download.zip");
        websave(outer, zipURL);
        unzip(outer, fullfile(root, "data"));
        inner = fullfile(root, "data", "UCI HAR Dataset.zip");   % the archive inside the archive
        if isfile(inner), unzip(inner, fullfile(root, "data")); end
    catch err
        error("Automatic download failed (%s). Download manually from %s and place " + ...
              "'UCI HAR Dataset' inside data/.", err.message, sourceURL);
    end
end
assert(isfolder(dataDir), "Folder not found: %s", dataDir);

% Download date for the dataset record. Use the date of the first download for the whole group.
downloadDate = string(datetime("today", Format="MMMM d, yyyy"));

%% 3. Identify the files
% Each of the |train| and |test| folders contains:
%
% * |X_train.txt| / |X_test.txt|: 561 precomputed features per window (one row per window).
% * |y_train.txt| / |y_test.txt|: activity number 1 to 6.
% * |subject_train.txt| / |subject_test.txt|: subject number 1 to 30.
% * |Inertial Signals/|: 9 raw-signal files, one per channel, each row holding 128 samples of one window.
%
% Two files in the dataset root give the names: |activity_labels.txt| (activity names) and
% |features.txt| (561 feature names).
%
% *Channel order.* The 9 channels are stacked in this fixed order, which every later phase relies on:
% total acceleration x, y, z, then body acceleration x, y, z, then gyroscope (angular velocity) x, y, z.

fid = fopen(fullfile(dataDir, "activity_labels.txt"));
al = textscan(fid, "%d %s"); fclose(fid);
activityIDs   = double(al{1});
activityNames = lower(strrep(string(al{2}), "_", " "));   % e.g. "walking upstairs"

fid = fopen(fullfile(dataDir, "features.txt"));
fn = textscan(fid, "%d %s"); fclose(fid);
% Some feature names repeat in the original file, so make them valid and unique for use as table column names.
featureNames = matlab.lang.makeUnique(matlab.lang.makeValidName(string(fn{2})));
assert(numel(featureNames) == 561, "Expected 561 feature names.");

channels = ["total_acc_x" "total_acc_y" "total_acc_z" ...
            "body_acc_x"  "body_acc_y"  "body_acc_z" ...
            "body_gyro_x" "body_gyro_y" "body_gyro_z"];

%% 4. Import with readmatrix
% For each folder (|train| and |test|) the code reads the features, the labels, the subject numbers,
% and the 9 raw channels. The activity numbers become a categorical variable using the names
% from |activity_labels.txt|. The raw signals are stored as a numeric array of size
% N x 128 x 9: window, time step, channel.
%
% The "provider's test folder" (9 subjects) becomes the official test set in Phase 2.

S = struct();
for split = ["train" "test"]
    sd = fullfile(dataDir, split);
    S.(split).X       = readmatrix(fullfile(sd, "X_" + split + ".txt"));         % N x 561
    yNum              = readmatrix(fullfile(sd, "y_" + split + ".txt"));         % N x 1, values 1..6
    S.(split).subject = readmatrix(fullfile(sd, "subject_" + split + ".txt"));   % N x 1, values 1..30
    S.(split).Y       = categorical(yNum, activityIDs, activityNames);           % categorical labels

    N = size(S.(split).X, 1);
    S.(split).signals = zeros(N, 128, 9);
    for c = 1:9
        f = fullfile(sd, "Inertial Signals", channels(c) + "_" + split + ".txt");
        S.(split).signals(:, :, c) = readmatrix(f);
    end
end

%% 5. Sanity checks
% These quick checks stop the script if the import is broken. The full, documented
% data checks (missing values, windows per activity) are part of Phase 2.

for split = ["train" "test"]
    s = S.(split);
    N = size(s.X, 1);
    assert(size(s.X, 2) == 561,                       "%s: expected 561 features", split);
    assert(numel(s.Y) == N && numel(s.subject) == N,  "%s: label or subject row mismatch", split);
    assert(isequal(size(s.signals), [N 128 9]),       "%s: raw signal size mismatch", split);
    assert(~any(isundefined(s.Y)),                    "%s: undefined labels", split);
end

nTrain = size(S.train.X, 1);   nTest = size(S.test.X, 1);
subjTrainAll = unique(S.train.subject);   subjTestAll = unique(S.test.subject);
assert(isempty(intersect(subjTrainAll, subjTestAll)), "Train and test folders share subjects.");
fprintf("train: %d windows, %d subjects | test: %d windows, %d subjects | total: %d windows\n", ...
        nTrain, numel(subjTrainAll), nTest, numel(subjTestAll), nTrain + nTest);
% Expected for this dataset: 7352 + 2947 = 10299 windows; 21 + 9 = 30 subjects.

%% 6. Dataset record
% The first subsection of the report must state the source link, download date, license or terms
% of use as stated by the source, the number of windows and subjects in the train and test folders,
% and the MATLAB release. The table below holds these items and is saved as a CSV file.
%
% *Action for the group.* The license text below is the one expected on the UCI page
% (Creative Commons Attribution 4.0). Open the source page and confirm the wording on your download date.

item  = ["Source"; "Download date"; "License / terms of use"; "Files used"; ...
         "Train folder windows"; "Train folder subjects"; "Test folder windows"; ...
         "Test folder subjects"; "MATLAB version"; "MATLAB release"];
value = [sourceURL; downloadDate; ...
         "Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI page"; ...
         "X, y, subject files and 9 Inertial Signals files for train and test; activity_labels.txt; features.txt"; ...
         string(nTrain); string(numel(subjTrainAll)); string(nTest); string(numel(subjTestAll)); ...
         string(version); string(version("-release"))];
rec = table(item, value, VariableNames=["Item" "Value"]);
disp(rec);
writetable(rec, fullfile(root, "results", "dataset_record.csv"));

%% 7. Save the imported data
% Later scripts start with |load(fullfile(root,"results","phase1_import.mat"))|.
% The file is large (about 100 MB), so it uses the |-v7.3| format.
%
% *Do not submit* the |data/| folder or large result files. The dataset itself is not part of the submission.

X_train = S.train.X;  Y_train = S.train.Y;  subject_train = S.train.subject;  signals_train = S.train.signals;
X_test  = S.test.X;   Y_test  = S.test.Y;   subject_test  = S.test.subject;   signals_test  = S.test.signals;
save(fullfile(root, "results", "phase1_import.mat"), ...
     "X_train", "Y_train", "subject_train", "signals_train", ...
     "X_test",  "Y_test",  "subject_test",  "signals_test", ...
     "featureNames", "activityNames", "channels", "rec", "-v7.3");
fprintf("Saved results/phase1_import.mat and results/dataset_record.csv\n");

%% Checkpoint and notes for the next researcher
% *Checkpoint reached:* imported feature matrices, raw signals, labels, subject numbers, and the dataset record.
%
% *Variable guide.*
%
% * |X_train|, |X_test|: N x 561 features.
% * |Y_train|, |Y_test|: categorical activity labels (6 classes).
% * |subject_train|, |subject_test|: subject number of each window.
% * |signals_train|, |signals_test|: N x 128 x 9 raw signals. Use |squeeze(signals(i,:,:))| for one 128 x 9 window.
% * |featureNames|, |activityNames|, |channels|: names for the columns, classes, and channels.
%
% *Common problems.*
%
% * "Folder not found": the Current Folder is wrong, or the dataset is not inside |data/|.
% * Different window counts than 7352 and 2947: the dataset version differs. Stop and tell the Project Lead.
% * Out of memory: close other programs. The raw signals need roughly 100 MB.
