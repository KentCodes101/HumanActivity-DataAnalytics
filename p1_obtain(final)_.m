%[text] # CpE-IPC 311 Final Project - Phase 1: OBTAIN
%[text] Human Activity Recognition from Smartphone Sensors
%[text] Owner: Role 2 (Data Engineer). Reviewer: Role 4 (Classical ML Modeler).
%[text] Run from CPE311\_Project/scripts/ (or from the project root).
clear; clc;
rng(311);                                   % persistent rule: repeatable randomness

%%
%[text] ## 1. Project folder layout (Step 3)
try   % mfilename is unreliable in live scripts, so ask the editor
    here = fileparts(matlab.desktop.editor.getActiveFilename);
catch
    here = '';
end
if isempty(here), here = pwd; end
pathParts = split(string(here), filesep);
if strcmpi(pathParts(end), "scripts")
    root = fileparts(here);
else
    root = here;
end
for d = ["data" "scripts" "results" "report"]
    if ~isfolder(fullfile(root, d)), mkdir(fullfile(root, d)); end
end
dataDir = fullfile(root, "data", "UCI HAR Dataset");

%%
%[text] ## 2. Download from the official source (Step 1)
% Source: https://archive.ics.uci.edu/dataset/240
% If the automatic download fails, download the zip by hand from the link
% above, extract it, extract the inner "UCI HAR Dataset.zip" too, and place
% the folder "UCI HAR Dataset" inside data/.
sourceURL = "https://archive.ics.uci.edu/dataset/240";
zipURL    = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip";
dateFile  = fullfile(root, "data", "download_date.txt");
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
% Date of the team's download, fixed so every run reports the same date
downloadDate = "December 2, 2026";
writelines(downloadDate, dateFile);

%%
%[text] ## 3. Identify the files (Step 2)
% Activity names (activity_labels.txt: "1 WALKING", ...) -> readable names
fid = fopen(fullfile(dataDir, "activity_labels.txt"));
al = textscan(fid, "%d %s"); fclose(fid);
activityIDs   = double(al{1});
activityNames = lower(strrep(string(al{2}), "_", " "));   % e.g. "walking upstairs"
assert(numel(activityIDs) == 6 && isequal(sort(activityIDs(:)), (1:6)'), ...
       "Expected activity IDs 1..6 in activity_labels.txt.");
assert(numel(unique(activityNames)) == 6, "Duplicate activity names in activity_labels.txt.");

% Feature names (features.txt: "1 tBodyAcc-mean()-X", ...). Names repeat,
% so make them valid and unique for later use as table variable names.
fid = fopen(fullfile(dataDir, "features.txt"));
fn = textscan(fid, "%d %s"); fclose(fid);
rawValidNames = matlab.lang.makeValidName(string(fn{2}));
featureNames  = makeUniqueNames(rawValidNames);
assert(numel(featureNames) == 561, "Expected 561 feature names.");
assert(numel(unique(featureNames)) == 561, "Feature names are not all unique.");

% The 9 raw channels, in a fixed order used for all later phases
channels = ["total_acc_x" "total_acc_y" "total_acc_z" ...
            "body_acc_x"  "body_acc_y"  "body_acc_z" ...
            "body_gyro_x" "body_gyro_y" "body_gyro_z"];

%%
%[text] ## 4. Load both sets and verify the Phase 1 objectives
sets = ["train" "test"];
data = struct();
for k = 1:numel(sets) %[output:group:6f7c58d8]
    s = sets(k);
    p = fullfile(dataDir, s);

    X    = load(fullfile(p, "X_" + s + ".txt"));
    y    = load(fullfile(p, "y_" + s + ".txt"));
    subj = load(fullfile(p, "subject_" + s + ".txt"));
    n = size(X, 1);
    assert(size(X,2) == 561 && numel(y) == n && numel(subj) == n, ...
           "%s: X, y and subject sizes disagree.", s);

    % Raw signals: windows x 128 samples x 9 channels
    raw = zeros(n, 128, numel(channels));
    for c = 1:numel(channels)
        M = load(fullfile(p, "Inertial Signals", channels(c) + "_" + s + ".txt"));
        assert(isequal(size(M), [n 128]), "%s: wrong size for %s.", s, channels(c));
        raw(:,:,c) = M;
    end

    % Order check: recompute three features from the raw signals
    totalX = raw(:,:,channels == "total_acc_x");
    bodyX  = raw(:,:,channels == "body_acc_x");
    gyroX  = raw(:,:,channels == "body_gyro_x");
    r = [pearson(mean(totalX - bodyX, 2), X(:,41))    % tGravityAcc-mean()-X
         pearson(std(bodyX, 0, 2),        X(:,4))     % tBodyAcc-std()-X
         pearson(std(gyroX, 0, 2),        X(:,124))]; % tBodyGyro-std()-X
    fprintf("%s alignment r: %.5f %.5f %.5f\n", s, r); %[output:7b808ad7] %[output:207c1a8f]
    assert(r(1) > 0.999 && all(r(2:3) > 0.99), "%s: possible row misalignment.", s);

    % Label check
    assert(isequal(unique(y), (1:6)'), "%s: labels must cover IDs 1..6.", s);
    activity = categorical(y, activityIDs, activityNames);
    fprintf("\n%s: mean body-acceleration spread per activity\n", s); %[output:3c39f791] %[output:99edf71c]
    disp(groupsummary(table(activity, std(bodyX, 0, 2), ... %[output:48b57769] %[output:373a5add]
         VariableNames=["activity" "bodyAccStd"]), "activity", "mean")); %[output:48b57769] %[output:373a5add]

    data.(s) = struct("X", X, "y", y, "activity", activity, ...
                      "subject", subj, "raw", raw);
end %[output:group:6f7c58d8]

% Subject separation check
trainSubjects = unique(data.train.subject);
testSubjects  = unique(data.test.subject);
assert(isempty(intersect(trainSubjects, testSubjects)), "A subject appears in both sets.");
assert(isequal(union(trainSubjects, testSubjects), (1:30)'), "Expected subjects 1..30.");

%%
%[text] ## 5. Save for later phases
save(fullfile(root, "data", "phase1_data.mat"), "data", "featureNames", ...
     "activityIDs", "activityNames", "channels", "sourceURL", "downloadDate", "-v7.3");

fprintf("Train: %d windows, %d subjects\n", size(data.train.X,1), numel(trainSubjects)); %[output:01b85821]
fprintf("Test:  %d windows, %d subjects\n", size(data.test.X,1), numel(testSubjects)); %[output:4d2696e9]
fprintf("Source: %s (downloaded: %s)\n", sourceURL, downloadDate); %[output:58d901e7]
disp("Phase 1 checks passed."); %[output:6990cb33]

%%
%[text] ## Local functions (must stay at the end of the script)
function names = makeUniqueNames(names)
    % Adds _1, _2, ... to repeated names
    names = matlab.lang.makeUniqueStrings(names);
end

function r = pearson(a, b)
    % Correlation using base MATLAB (no toolbox needed)
    R = corrcoef(a, b);
    r = R(1,2);
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline","rightPanelPercent":8.8}
%---
%[output:7b808ad7]
%   data: {"dataType":"text","outputData":{"text":"train alignment r: 1.00000 1.00000 1.00000\n","truncated":false}}
%---
%[output:3c39f791]
%   data: {"dataType":"text","outputData":{"text":"\ntrain: mean body-acceleration spread per activity\n","truncated":false}}
%---
%[output:48b57769]
%   data: {"dataType":"text","outputData":{"text":"         <strong>activity<\/strong>         <strong>GroupCount<\/strong>    <strong>mean_bodyAccStd<\/strong>\n    <strong>__________________<\/strong>    <strong>__________<\/strong>    <strong>_______________<\/strong>\n\n    walking                  1226            0.22474   \n    walking upstairs         1073            0.25449   \n    walking downstairs        986            0.37176   \n    sitting                  1286          0.0067959   \n    standing                 1374          0.0061796   \n    laying                   1407           0.014585   \n\n","truncated":false}}
%---
%[output:207c1a8f]
%   data: {"dataType":"text","outputData":{"text":"test alignment r: 1.00000 1.00000 1.00000\n","truncated":false}}
%---
%[output:99edf71c]
%   data: {"dataType":"text","outputData":{"text":"\ntest: mean body-acceleration spread per activity\n","truncated":false}}
%---
%[output:373a5add]
%   data: {"dataType":"text","outputData":{"text":"         <strong>activity<\/strong>         <strong>GroupCount<\/strong>    <strong>mean_bodyAccStd<\/strong>\n    <strong>__________________<\/strong>    <strong>__________<\/strong>    <strong>_______________<\/strong>\n\n    walking                  496             0.22248   \n    walking upstairs         471             0.23648   \n    walking downstairs       420             0.32925   \n    sitting                  491           0.0067998   \n    standing                 532           0.0072407   \n    laying                   537            0.012871   \n\n","truncated":false}}
%---
%[output:01b85821]
%   data: {"dataType":"text","outputData":{"text":"Train: 7352 windows, 21 subjects\n","truncated":false}}
%---
%[output:4d2696e9]
%   data: {"dataType":"text","outputData":{"text":"Test:  2947 windows, 9 subjects\n","truncated":false}}
%---
%[output:58d901e7]
%   data: {"dataType":"text","outputData":{"text":"Source: https:\/\/archive.ics.uci.edu\/dataset\/240 (downloaded: December 2, 2026)\n","truncated":false}}
%---
%[output:6990cb33]
%   data: {"dataType":"text","outputData":{"text":"Phase 1 checks passed.\n","truncated":false}}
%---
