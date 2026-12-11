%[text] # CpE-IPC 311 Final Project - Phase 5, Step 2: Judge Differences with Care
%[text] Human Activity Recognition from Smartphone Sensors
%[text] Owner: Role 1 (Project Lead and Integrator). Reviewer: Role 2 (Data Engineer).
%[text] This step compares the test accuracy of the three models and decides whether each difference supports a claim that one model is better. The handout does not allow such a claim from a difference smaller than the spread of the per-subject accuracies in Step 4.
%[text] Inputs (nothing is retrained and no model is run on the test set here):
%[text] - `results/phase2_data.mat` (YTest and subjTest, from Phase 2)
%[text] - `results/yfitH0.mat`, `results/yfitH1.mat`, `results/yfitH2.mat` (saved test-set predictions, from Phase 4)
%[text] - `results/metrics_phase5.csv` (from `p5_interpret.m`)
%[text] - `results/p5_step4_per_subject_all_models.csv`, `results/p5_step4_per_subject.mat` (from Step 4) \
%[text] Outputs: `results/p5_step2_model_comparison.md`, `results/p5_step2_model_comparison.mat`, `results/p5_step2_pairs.csv`, and `results/p5_step2_audit.csv`.
rng(311);                                   % persistent rule: repeatable randomness
audit = table(strings(0,1), strings(0,1), VariableNames=["Check" "Result"]);
%%
%[text] ## 1. Locate the project and check that every input exists
scriptPath = mfilename("fullpath");
if isempty(scriptPath) || contains(string(scriptPath), string(tempdir), IgnoreCase=true)
    try   % the Live Editor can run a temporary copy of the script
        scriptPath = matlab.desktop.editor.getActiveFilename;
    catch
        scriptPath = "";
    end
end
if strlength(string(scriptPath)) > 0 && ~contains(string(scriptPath), string(tempdir), IgnoreCase=true)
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

required = ["phase2_data.mat" "yfitH0.mat" "yfitH1.mat" "yfitH2.mat" "metrics_phase5.csv" ...
    "p5_step4_per_subject_all_models.csv" "p5_step4_per_subject.mat"];
present = isfile(fullfile(resDir, required));
disp(table(required', present', VariableNames=["File" "Present"])); %[output:472ebee2]
assert(all(present), "Missing input(s) in results/: %s", strjoin(required(~present), ", "));
%%
%[text] ## 2. Overall and per-subject test accuracy
%[text] Both are computed from the saved predictions.
P = load(fullfile(resDir, "phase2_data.mat"), "YTest", "subjTest");
YTest = P.YTest(:); subjTest = P.subjTest(:);
nTest = numel(YTest);
subjects = unique(subjTest);
nSubj = numel(subjects);
audit = addCheck(audit, "2,947 test windows from 9 subjects", ...
    nTest == 2947 && numel(subjTest) == nTest && nSubj == 9);

codes = ["H0" "H1" "H2"];
correct = false(nTest, 3);
for k = 1:3
    varName = "yfit" + codes(k);
    S = load(fullfile(resDir, varName + ".mat"), varName);
    y = S.(varName);
    y = y(:);
    audit = addCheck(audit, varName + " is complete and has one entry per window", ...
        iscategorical(y) && numel(y) == nTest && ~any(isundefined(y)));
    correct(:, k) = string(y) == string(YTest);
end

testAccuracy = 100 * mean(correct, 1);
subjAcc = zeros(nSubj, 3);
for i = 1:nSubj
    subjAcc(i, :) = 100 * mean(correct(subjTest == subjects(i), :), 1);
end
disp(array2table([double(subjects) round(subjAcc, 2)], VariableNames=["Subject" codes])); %[output:96120dd2]
fprintf("Overall test accuracy: H0 %.2f%% | H1 %.2f%% | H2 %.2f%%n", testAccuracy); %[output:30735277]
%%
%[text] ## 3. Cross-check against `p5_interpret.m` and Step 4
%[text] Any mismatch stops the script.
M = readtable(fullfile(resDir, "metrics_phase5.csv"), TextType="string");
valAcc = zeros(1, 3);
for k = 1:3
    row = M(startsWith(M.Model, codes(k)), :);
    audit = addCheck(audit, codes(k) + " has exactly one row in metrics_phase5.csv", height(row) == 1);
    audit = addCheck(audit, codes(k) + " test accuracy matches metrics_phase5.csv", ...
        abs(row.TestAccuracy - testAccuracy(k)) < 1e-6);
    valAcc(k) = row.ValidationSubjectAccuracy;
end

T4 = readtable(fullfile(resDir, "p5_step4_per_subject_all_models.csv"));
audit = addCheck(audit, "Step 4 table lists the same nine subjects", ...
    all(ismember(["Subject" codes], string(T4.Properties.VariableNames))) && ...
    height(T4) == nSubj && isequal(T4.Subject(:), subjects(:)));
audit = addCheck(audit, "Per-subject accuracies match Step 4 (2 decimals)", ...
    max(abs(T4{:, codes} - subjAcc), [], "all") <= 0.005 + 1e-9);

S4 = load(fullfile(resDir, "p5_step4_per_subject.mat"), "bestIdx", "bestModel", "spreadRange", "spreadSD");
bestIdx = S4.bestIdx;
[~, bestByVal] = max(valAcc);
audit = addCheck(audit, "Step 4 used the best model by validation accuracy", ...
    bestIdx == bestByVal && startsWith(string(S4.bestModel), codes(bestByVal)));

spreadRange = max(subjAcc(:, bestIdx)) - min(subjAcc(:, bestIdx));
spreadSD = std(subjAcc(:, bestIdx));
audit = addCheck(audit, "Per-subject range and SD match Step 4", ...
    abs(spreadRange - S4.spreadRange) < 1e-9 && abs(spreadSD - S4.spreadSD) < 1e-9);
fprintf("Best model: %s | per-subject range %.2f points | SD %.2f points\n", ... %[output:group:15cbdfcd] %[output:9d6a6538]
    codes(bestIdx), spreadRange, spreadSD); %[output:group:15cbdfcd] %[output:9d6a6538]
%%
%[text] ## 4. Judge each pair of models
%[text] The spread is the range of the best model's nine per-subject accuracies. A smaller difference is not enough to claim a winner. As an added team criterion (not in the handout), a model that scores higher on all nine subjects is reported as consistently better.
pairs = [1 2; 1 3; 2 3];
nPairs = size(pairs, 1);
pairName = strings(nPairs, 1); diffPts = zeros(nPairs, 1); subjectWins = strings(nPairs, 1);
claim = strings(nPairs, 1); basis = strings(nPairs, 1); exceedsSD = false(nPairs, 1);
summary = strings(nPairs, 1);

for p = 1:nPairs
    a = pairs(p, 1); b = pairs(p, 2);
    d = testAccuracy(b) - testAccuracy(a);
    winsA = sum(subjAcc(:, a) > subjAcc(:, b));
    winsB = sum(subjAcc(:, b) > subjAcc(:, a));
    ties = nSubj - winsA - winsB;
    leader = codes(a);
    if d > 0, leader = codes(b); end

    pairName(p) = codes(a) + " vs " + codes(b);
    diffPts(p) = abs(d);
    subjectWins(p) = sprintf("%s %d, %s %d, tie %d", codes(a), winsA, codes(b), winsB, ties);
    exceedsSD(p) = abs(d) >= spreadSD;

    opening = sprintf("%s vs %s: test accuracy %.2f%% vs %.2f%% (difference %.2f points).", ...
        codes(a), codes(b), testAccuracy(a), testAccuracy(b), abs(d));

    if abs(d) >= spreadRange
        claim(p) = leader;
        basis(p) = "handout rule";
        summary(p) = opening + sprintf(" The difference is not smaller than the per-subject range of %.2f points, so %s is reported as better.", ...
            spreadRange, leader);
    elseif winsA == nSubj || winsB == nSubj
        claim(p) = leader;
        basis(p) = "team criterion";
        summary(p) = opening + sprintf(" The difference is smaller than the per-subject range of %.2f points, so under the handout rule it does not by itself show a winner.", ...
            spreadRange) + sprintf(" As an added team criterion, %s scored higher on all %d test subjects, which we report as a consistent advantage.", ...
            leader, nSubj);
    else
        claim(p) = "no winner";
        basis(p) = "none";
        summary(p) = opening + sprintf(" The difference is smaller than the per-subject range of %.2f points and neither model is higher on every subject (%s).", ...
            spreadRange, subjectWins(p)) + " We do not claim a winner. This does not show that the two models perform equally.";
    end
end

verdicts = table(pairName, round(diffPts, 2), subjectWins, claim, basis, ...
    VariableNames=["Pair" "Diff_pts" "SubjectWins" "Claim" "Basis"]);
disp(verdicts); %[output:97252d03]
for p = 1:nPairs %[output:group:040ef91b]
    printWrapped(summary(p), 90); %[output:763ec8fe]
    fprintf("\n");
end %[output:group:040ef91b]
%%
%[text] ## 5. Range compared with standard deviation
%[text] Shown for information only. The verdicts use the range.
disp(table(pairName, round(diffPts, 2), diffPts >= spreadRange, exceedsSD, ... %[output:group:9c0e1547] %[output:600928fc]
    VariableNames=["Pair" "Diff_pts" "AtLeastRange" "AtLeastSD"])); %[output:group:9c0e1547] %[output:600928fc]
%%
%[text] ## 6. What this means for Research Question 1
rq1 = strings(3, 1);

if claim(3) == "no winner"
    rq1(1) = sprintf("LSTM vs engineered features: H1 reached %.2f%% and H2 reached %.2f%%. The difference is too small relative to the per-subject variation to name a winner, which is not proof that they are equal.", ...
        testAccuracy(2), testAccuracy(3));
else
    rq1(1) = sprintf("LSTM vs engineered features: %s is reported as better (basis: %s).", claim(3), basis(3));
end

for p = 1:2
    other = codes(pairs(p, 2));
    if claim(p) == other
        rq1(p+1) = sprintf("%s vs simple statistics: %s is reported as better than H0 (basis: %s).", other, other, basis(p));
    elseif claim(p) == "no winner"
        rq1(p+1) = sprintf("%s vs simple statistics: %.2f%% vs %.2f%%, but we cannot claim that %s is better than H0.", ...
            other, testAccuracy(pairs(p, 2)), testAccuracy(1), other);
    else
        rq1(p+1) = sprintf("%s vs simple statistics: H0 is reported as better (basis: %s).", other, basis(p));
    end
end

for q = 1:numel(rq1) %[output:group:0e7384ad]
    printWrapped(rq1(q), 90); %[output:8b511318]
    fprintf("\n");
end %[output:group:0e7384ad]
%%
%[text] ## 7. Save the results for the Project Lead
intro = "Handout rule: do not claim that one model is better on the basis of a difference smaller than the per-subject spread. " + ...
    "We measure the spread as the range of the best model (" + codes(bestIdx) + "), " + sprintf("%.2f", spreadRange) + " percentage points. " + ...
    "As an added team criterion, not part of the handout, we also report when one model is higher on all nine test subjects.";
mdLines = ["# Phase 5 Step 2: Judging model differences"; ""; intro; ""; ...
    "## Pairwise comparisons"; ""; "- " + summary; ""; ...
    "## Meaning for Research Question 1"; ""; "- " + rq1];
writelines(mdLines, fullfile(resDir, "p5_step2_model_comparison.md"));
writetable(verdicts, fullfile(resDir, "p5_step2_pairs.csv"));
save(fullfile(resDir, "p5_step2_model_comparison.mat"), "testAccuracy", "summary", "codes", "pairs", ...
    "verdicts", "rq1", "subjAcc", "spreadRange", "spreadSD");
writetable(audit, fullfile(resDir, "p5_step2_audit.csv"));
fprintf("Saved the Step 2 files in results/.\n"); %[output:2b1ec57e]
%%
%[text] ## 8. Audit summary
disp(audit); %[output:98a62e35]
fprintf("%d of %d checks passed.\n", sum(audit.Result == "pass"), height(audit)); %[output:25246cd2]
%%
%[text] ## Local functions (must stay at the end of the script)
function audit = addCheck(audit, description, condition)
    condition = all(condition(:));
    assert(condition, "Check failed: %s", description);
    audit = [audit; table(string(description), "pass", VariableNames=["Check" "Result"])];
end

function printWrapped(txt, width)
    words = split(string(txt), " ");
    line = "";
    for w = words'
        if line == ""
            line = w;
        elseif strlength(line) + strlength(w) + 1 > width
            fprintf("%s\n", line);
            line = "  " + w;
        else
            line = line + " " + w;
        end
    end
    fprintf("%s\n", line);
end

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright","rightPanelPercent":6}
%---
%[output:472ebee2]
%   data: {"dataType":"text","outputData":{"text":"                    <strong>File<\/strong>                     <strong>Present<\/strong>\n    <strong>_____________________________________<\/strong>    <strong>_______<\/strong>\n\n    \"phase2_data.mat\"                         true  \n    \"yfitH0.mat\"                              true  \n    \"yfitH1.mat\"                              true  \n    \"yfitH2.mat\"                              true  \n    \"metrics_phase5.csv\"                      true  \n    \"p5_step4_per_subject_all_models.csv\"     true  \n    \"p5_step4_per_subject.mat\"                true  \n\n","truncated":false}}
%---
%[output:96120dd2]
%   data: {"dataType":"text","outputData":{"text":"    <strong>Subject<\/strong>     <strong>H0<\/strong>       <strong>H1<\/strong>       <strong>H2<\/strong>  \n    <strong>_______<\/strong>    <strong>_____<\/strong>    <strong>_____<\/strong>    <strong>_____<\/strong>\n\n       2       62.25    97.02    88.41\n       4       76.97    90.54    93.69\n       9       70.14    86.11    88.19\n      10       72.79    87.07    64.63\n      12       80.63    93.44    87.19\n      13       90.52    97.25     94.8\n      18       86.26    96.15     95.6\n      20       85.31    92.94    90.96\n      24       92.91     97.9      100\n\n","truncated":false}}
%---
%[output:30735277]
%   data: {"dataType":"text","outputData":{"text":"Overall test accuracy: H0 80.49% | H1 93.42% | H2 89.85%n","truncated":false}}
%---
%[output:9d6a6538]
%   data: {"dataType":"text","outputData":{"text":"Best model: H2 | per-subject range 35.37 points | SD 10.14 points\n","truncated":false}}
%---
%[output:97252d03]
%   data: {"dataType":"text","outputData":{"text":"       <strong>Pair<\/strong>       <strong>Diff_pts<\/strong>        <strong>SubjectWins<\/strong>           <strong>Claim<\/strong>            <strong>Basis<\/strong>      \n    <strong>__________<\/strong>    <strong>________<\/strong>    <strong>___________________<\/strong>    <strong>___________<\/strong>    <strong>________________<\/strong>\n\n    \"H0 vs H1\"     12.93      \"H0 0, H1 9, tie 0\"    \"H1\"           \"team criterion\"\n    \"H0 vs H2\"      9.37      \"H0 1, H2 8, tie 0\"    \"no winner\"    \"none\"          \n    \"H1 vs H2\"      3.56      \"H1 6, H2 3, tie 0\"    \"no winner\"    \"none\"          \n\n","truncated":false}}
%---
%[output:763ec8fe]
%   data: {"dataType":"text","outputData":{"text":"H0 vs H1: test accuracy 80.49% vs 93.42% (difference 12.93 points). The difference is\n  smaller than the per-subject range of 35.37 points, so under the handout rule it does\n  not by itself show a winner. As an added team criterion, H1 scored higher on all 9 test\n  subjects, which we report as a consistent advantage.\nH0 vs H2: test accuracy 80.49% vs 89.85% (difference 9.37 points). The difference is\n  smaller than the per-subject range of 35.37 points and neither model is higher on every\n  subject (H0 1, H2 8, tie 0). We do not claim a winner. This does not show that the two\n  models perform equally.\nH1 vs H2: test accuracy 93.42% vs 89.85% (difference 3.56 points). The difference is\n  smaller than the per-subject range of 35.37 points and neither model is higher on every\n  subject (H1 6, H2 3, tie 0). We do not claim a winner. This does not show that the two\n  models perform equally.\n","truncated":false}}
%---
%[output:600928fc]
%   data: {"dataType":"text","outputData":{"text":"       <strong>Pair<\/strong>       <strong>Diff_pts<\/strong>    <strong>AtLeastRange<\/strong>    <strong>AtLeastSD<\/strong>\n    <strong>__________<\/strong>    <strong>________<\/strong>    <strong>____________<\/strong>    <strong>_________<\/strong>\n\n    \"H0 vs H1\"     12.93         false          true   \n    \"H0 vs H2\"      9.37         false          false  \n    \"H1 vs H2\"      3.56         false          false  \n\n","truncated":false}}
%---
%[output:8b511318]
%   data: {"dataType":"text","outputData":{"text":"LSTM vs engineered features: H1 reached 93.42% and H2 reached 89.85%. The difference is\n  too small relative to the per-subject variation to name a winner, which is not proof\n  that they are equal.\nH1 vs simple statistics: H1 is reported as better than H0 (basis: team criterion).\nH2 vs simple statistics: 89.85% vs 80.49%, but we cannot claim that H2 is better than H0.\n","truncated":false}}
%---
%[output:2b1ec57e]
%   data: {"dataType":"text","outputData":{"text":"Saved the Step 2 files in results\/.\n","truncated":false}}
%---
%[output:98a62e35]
%   data: {"dataType":"text","outputData":{"text":"                           <strong>Check<\/strong>                           <strong>Result<\/strong>\n    <strong>___________________________________________________<\/strong>    <strong>______<\/strong>\n\n    \"2,947 test windows from 9 subjects\"                   \"pass\"\n    \"yfitH0 is complete and has one entry per window\"      \"pass\"\n    \"yfitH1 is complete and has one entry per window\"      \"pass\"\n    \"yfitH2 is complete and has one entry per window\"      \"pass\"\n    \"H0 has exactly one row in metrics_phase5.csv\"         \"pass\"\n    \"H0 test accuracy matches metrics_phase5.csv\"          \"pass\"\n    \"H1 has exactly one row in metrics_phase5.csv\"         \"pass\"\n    \"H1 test accuracy matches metrics_phase5.csv\"          \"pass\"\n    \"H2 has exactly one row in metrics_phase5.csv\"         \"pass\"\n    \"H2 test accuracy matches metrics_phase5.csv\"          \"pass\"\n    \"Step 4 table lists the same nine subjects\"            \"pass\"\n    \"Per-subject accuracies match Step 4 (2 decimals)\"     \"pass\"\n    \"Step 4 used the best model by validation accuracy\"    \"pass\"\n    \"Per-subject range and SD match Step 4\"                \"pass\"\n\n","truncated":false}}
%---
%[output:25246cd2]
%   data: {"dataType":"text","outputData":{"text":"14 of 14 checks passed.\n","truncated":false}}
%---
