%% Log H0 models exported from Classification Learner (validation subjects only)
% 1. In the app, export each trained model to the workspace (any variable name).
% 2. Run this script from the scripts folder.
% 3. Type each model's app cross-validation accuracy into the CSV.
% This script never uses T0test.
res = fullfile(fileparts(pwd), "results");
load(fullfile(res, "h0_tables.mat"), "T0val");
Model = strings(0,1); ValSubjectAccuracy = zeros(0,1);
names = string(who)';
for n = names
    m = eval(n);
    if isstruct(m) && isscalar(m) && isfield(m, "predictFcn") && ...
            all(ismember(m.RequiredVariables, T0val.Properties.VariableNames))
        Model(end+1,1) = n;
        ValSubjectAccuracy(end+1,1) = 100*mean(m.predictFcn(T0val) == T0val.Activity);
    end
end
assert(~isempty(Model), "No exported H0 models found in the workspace.");
AppCVAccuracy = NaN(numel(Model), 1);
log = sortrows(table(Model, AppCVAccuracy, ValSubjectAccuracy), "ValSubjectAccuracy", "descend")
writetable(log, fullfile(res, "settings_log_H0_app.csv"));
