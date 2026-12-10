% CpE-IPC 311 Final Project - Phase 5, Step 2: Judge model differences
% Human Activity Recognition from Smartphone Sensors
% Owner: Role 1 (Project Lead and Integrator). Reviewer: Role 2 (Data Engineer).
%
% This step compares the finalized models using the per-subject results from
% Step 4. It does not retrain or re-evaluate any model. A difference smaller
% than the best model's per-subject spread is not called a reliable winner
% unless the advantage is consistent on every subject.
rng(311);                                   % persistent rule: repeatable randomness

%% 1. Load the completed metrics and per-subject results
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if ~isempty(scriptPath) && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    here = fileparts(scriptPath);
else
    here = pwd;
end
[~, folderName] = fileparts(here);
if strcmpi(folderName, "scripts")
    root = fileparts(here);
else
    root = here;
end
resDir = fullfile(root, "results");

required = ["metrics_phase5.csv" "p5_step4_per_subject_all_models.csv" "p5_step4_per_subject.mat"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"]));
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));

metrics = readtable(fullfile(resDir, "metrics_phase5.csv"), TextType="string");
subjectTable = readtable(fullfile(resDir, "p5_step4_per_subject_all_models.csv"));
S = load(fullfile(resDir, "p5_step4_per_subject.mat"), "bestModel", "spreadRange");
codes = ["H0" "H1" "H2"];
assert(all(ismember(codes, subjectTable.Properties.VariableNames)), "Per-subject table is missing an H0, H1, or H2 column.");
assert(height(subjectTable) == 9, "Expected nine test subjects.");

testAccuracy = zeros(1,3);
for k = 1:3
    row = metrics(contains(metrics.Model, codes(k)), :);
    assert(height(row) == 1, "Metrics row for %s is missing or duplicated.", codes(k));
    testAccuracy(k) = row.TestAccuracy;
end

%% 2. Compare each pair using subject-level consistency
pairs = [1 2; 1 3; 2 3];
lines = ["# Phase 5 Step 2: Judging model differences"; ""; ...
    "The best model by validation-subject accuracy is " + string(S.bestModel) + ". Its per-subject accuracy range is " + sprintf("%.2f", S.spreadRange) + " percentage points. A smaller overall difference is not treated as decisive unless one model wins on every subject."; ""];
lines = [lines; strings(2*size(pairs,1),1)];
lineIndex = 5;
summary = strings(size(pairs,1),1);
for p = 1:size(pairs,1)
    a = pairs(p,1); b = pairs(p,2);
    d = testAccuracy(b) - testAccuracy(a);
    winsA = sum(subjectTable.(codes(a)) > subjectTable.(codes(b)));
    winsB = sum(subjectTable.(codes(b)) > subjectTable.(codes(a)));
    ties = height(subjectTable) - winsA - winsB;
    leader = codes(a);
    if d > 0, leader = codes(b); end
    if abs(d) >= S.spreadRange
        verdict = leader + " has a difference larger than the per-subject range.";
    elseif winsA == height(subjectTable) || winsB == height(subjectTable)
        verdict = leader + " has a consistent advantage on all nine subjects despite a smaller difference.";
    else
        verdict = "Do not claim a winner: the difference is smaller than the range and is not consistent across subjects.";
    end
    summary(p) = sprintf("%s vs %s: test accuracies %.2f%% vs %.2f%% (difference %.2f points); subject wins %s=%d, %s=%d, ties=%d. %s", ...
        codes(a), codes(b), testAccuracy(a), testAccuracy(b), abs(d), codes(a), winsA, codes(b), winsB, ties, verdict);
    lines(lineIndex:lineIndex+1) = [summary(p); ""];
    lineIndex = lineIndex + 2;
end

%% 3. Save the written handoff
writelines(lines, fullfile(resDir, "p5_step2_model_comparison.md"));
save(fullfile(resDir, "p5_step2_model_comparison.mat"), "testAccuracy", "summary", "codes", "pairs");
fprintf("Saved p5_step2_model_comparison.md and p5_step2_model_comparison.mat.\n");
