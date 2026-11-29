% This file finishes the nine body part test without running the models again.
% It reads the saved results and turns them into a ranked list and four tables for the paper.
% finalize_nine_organ_benchmark.m
% Finalise the full 9-organ benchmark WITHOUT refitting.
% Loads octave/results/benchmark_full.mat (all 9 folds, saved before the
% Wilcoxon vertcat error) and runs only the summary, Wilcoxon and CSV
% stage that the original run never reached. The two bugs that stopped
% the original run are fixed here: per-experiment vectors are joined
% with horzcat (not vertcat), and the per-experiment CSV is built
% column by column into an nExperiments x nModels matrix.
% Saves benchmark_results.csv, benchmark_results_cohorts.csv,
% benchmark_per_experiment.csv and benchmark_wilcoxon.csv to ../results/.

% This step loads the saved nine fold results so nothing needs to be run again.
load(fullfile('..', 'results', 'benchmark_full.mat'));
nFolds = numel(evalOrgans);
nModels = numel(modelNames);
fprintf('\nLoaded benchmark_full.mat: %d folds, %d models.\n', nFolds, nModels);

% ---- Mean across the 9 organs, model leaderboard, composite ranking ----
% This step averages the scores across all nine body parts and ranks the models.
% The top model is the one with the best combined score.
% Composite per model = mean r_deg50 + mean r_all - mean MSE / mean Ridge MSE.
% Higher is better. The model selector ranks by composite and by each metric.
fprintf('\n=== FULL 9-ORGAN BENCHMARK LEADERBOARD (mean across all 9 folds) ===\n');
fprintf('%-12s %8s %8s %8s %8s %8s %10s\n', 'Model', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread', 'composite');
mMSE = mean(benchMSE, 1); mRall = mean(benchRall, 1); mRdeg = mean(benchRdeg, 1);
mPrec = mean(benchPrec, 1); mSpr = mean(benchSpread, 1);
mMSEsh = mean(benchMSEsh, 1); mRallsh = mean(benchRallsh, 1); mRdegsh = mean(benchRdegsh, 1);
mMSEun = mean(benchMSEun, 1); mRallun = mean(benchRallun, 1); mRdegun = mean(benchRdegun, 1);
comp = mRdeg + mRall - mMSE / mMSE(1);
[compSorted, compOrder] = sort(comp, 'descend');
for ri = 1:nModels
    mi = compOrder(ri);
    fprintf('%-12s %8.4f %8.4f %8.4f %8.4f %8.4f %10.4f\n', modelNames{mi}, mMSE(mi), mRall(mi), mRdeg(mi), mPrec(mi), mSpr(mi), comp(mi));
end
fprintf('\nRanked by composite (best first): ');
for ri = 1:nModels
    fprintf('%s ', modelNames{compOrder(ri)});
end
fprintf('\n');
fprintf('Champion: %s (composite %.4f).\n', modelNames{compOrder(1)}, comp(compOrder(1)));
fprintf('Champion vs Ridge: MSE ratio %.3f, r_all %+.4f, r_deg50 %+.4f.\n', ...
    mMSE(compOrder(1)) / mMSE(1), mRall(compOrder(1)) - mRall(1), mRdeg(compOrder(1)) - mRdeg(1));
if mRdeg(compOrder(1)) >= 0.70
    fprintf('VERDICT: the champion CROSSES 0.70 on mean test r_deg50 across all 9 organs.\n');
else
    fprintf('VERDICT: the champion does NOT reach 0.70 on mean test r_deg50 across all 9 organs (best %.4f).\n', max(mRdeg));
end

% ---- Per-organ breakdown (All cohort) ----
% This step prints the scores body part by body part so hard parts stand out.
fprintf('\n=== Per-organ test r_deg50 (All cohort) ===\n');
fprintf('%-10s', 'Organ');
for mi = 1:nModels
    fprintf(' %10s', modelNames{mi});
end
fprintf('\n');
% Print one row per organ, so the hard and easy organs are easy to compare.
for fi = 1:nFolds
    fprintf('%-10s', foldResults(fi).organ);
    for mi = 1:nModels
        fprintf(' %10.4f', benchRdeg(fi, mi));
    end
    fprintf('\n');
end
fprintf('=== Per-organ test r_all (All cohort) ===\n');
fprintf('%-10s', 'Organ');
for mi = 1:nModels
    fprintf(' %10s', modelNames{mi});
end
fprintf('\n');
for fi = 1:nFolds
    fprintf('%-10s', foldResults(fi).organ);
    for mi = 1:nModels
        fprintf(' %10.4f', benchRall(fi, mi));
    end
    fprintf('\n');
end
fprintf('=== Per-organ test MSE (All cohort) ===\n');
fprintf('%-10s', 'Organ');
for mi = 1:nModels
    fprintf(' %10s', modelNames{mi});
end
fprintf('\n');
for fi = 1:nFolds
    fprintf('%-10s', foldResults(fi).organ);
    for mi = 1:nModels
        fprintf(' %10.4f', benchMSE(fi, mi));
    end
    fprintf('\n');
end
fprintf('=== Unseen-drug test r_deg50 (mean across folds with unseen drugs) ===\n');
for mi = 1:nModels
    fprintf('%-12s %.4f\n', modelNames{mi}, mean(benchRdegun(:, mi), 'omitnan'));
end

% ---- Wilcoxon signed-rank p-values (each model vs Ridge) ----
% This step checks if each model truly beats the simple baseline or if the gap could be chance.
% It pairs the scores experiment by experiment before it compares them.
% Paired by experiment: per-experiment r_all and MSE, concatenated across
% all 9 folds. signrank tests whether the median paired difference is 0.
fprintf('\n=== Wilcoxon signed-rank p-values vs Ridge (per-experiment, all 9 folds) ===\n');
pRall = NaN(1, nModels); pMSE = NaN(1, nModels);
rallRidgeAll = horzcat(perExpRall{:, 1});
mseRidgeAll = horzcat(perExpMSE{:, 1});
fprintf('%-12s %12s %12s\n', 'Model', 'p (r_all)', 'p (MSE)');
for mi = 2:nModels
    rallModelAll = horzcat(perExpRall{:, mi});
    mseModelAll = horzcat(perExpMSE{:, mi});
    [pR, ~, ~] = signrank(rallModelAll, rallRidgeAll);
    [pM, ~, ~] = signrank(mseModelAll, mseRidgeAll);
    pRall(mi) = pR; pMSE(mi) = pM;
    fprintf('%-12s %12.4g %12.4g\n', modelNames{mi}, pR, pM);
end

% ---- Write CSVs ----
% This step writes the results into plain tables that the paper and the figures can read.
% benchmark_results.csv: one row per model, mean across the 9 folds (All).
T = table(modelNames', mMSE', mRall', mRdeg', mPrec', mSpr', comp', ...
    'VariableNames', {'Model', 'MSE', 'r_all', 'r_deg50', 'prec20', 'spread', 'composite'});
writetable(T, fullfile('..', 'results', 'benchmark_results.csv'));
% benchmark_results_cohorts.csv: one row per organ x model x cohort.
orgCol = {}; modelCol = {}; cohortCol = {}; mseCol = []; rallCol = []; rdegCol = [];
for fi = 1:nFolds
    for mi = 1:nModels
        orgCol{end+1} = foldResults(fi).organ; modelCol{end+1} = modelNames{mi}; cohortCol{end+1} = 'All';
        mseCol(end+1) = benchMSE(fi, mi); rallCol(end+1) = benchRall(fi, mi); rdegCol(end+1) = benchRdeg(fi, mi);
        orgCol{end+1} = foldResults(fi).organ; modelCol{end+1} = modelNames{mi}; cohortCol{end+1} = 'Shared';
        mseCol(end+1) = benchMSEsh(fi, mi); rallCol(end+1) = benchRallsh(fi, mi); rdegCol(end+1) = benchRdegsh(fi, mi);
        orgCol{end+1} = foldResults(fi).organ; modelCol{end+1} = modelNames{mi}; cohortCol{end+1} = 'Unseen';
        mseCol(end+1) = benchMSEun(fi, mi); rallCol(end+1) = benchRallun(fi, mi); rdegCol(end+1) = benchRdegun(fi, mi);
    end
end
TC = table(orgCol', modelCol', cohortCol', mseCol', rallCol', rdegCol', ...
    'VariableNames', {'Organ', 'Model', 'Cohort', 'MSE', 'r_all', 'r_deg50'});
writetable(TC, fullfile('..', 'results', 'benchmark_results_cohorts.csv'));
% benchmark_per_experiment.csv: one row per experiment, r_all and MSE per model.
expOrgan = {}; expIdx = []; expShared = [];
rallPer = zeros(0, nModels); msePer = zeros(0, nModels);
for fi = 1:nFolds
    nE = numel(perExpRall{fi, 1});
    isSh = foldResults(fi).isSharedTest;
% Fill in the per-experiment table one row at a time.
    for e = 1:nE
        expOrgan{end+1} = foldResults(fi).organ;
        expIdx(end+1) = e;
        expShared(end+1) = isSh(e);
    end
    foldRall = zeros(nE, nModels);
    foldMse = zeros(nE, nModels);
    for mi = 1:nModels
        foldRall(:, mi) = perExpRall{fi, mi}.';
        foldMse(:, mi) = perExpMSE{fi, mi}.';
    end
    rallPer = [rallPer; foldRall];
    msePer = [msePer; foldMse];
end
% Wilcoxon p-values CSV (written first, so it is safe).
TW = table(modelNames', pRall', pMSE', 'VariableNames', {'Model', 'p_r_all_vs_Ridge', 'p_MSE_vs_Ridge'});
writetable(TW, fullfile('..', 'results', 'benchmark_wilcoxon.csv'));
% Per-experiment table, built column by column with explicit names.
TE = table(expOrgan', expIdx', expShared', 'VariableNames', {'Organ', 'Experiment', 'isShared'});
for mi = 1:nModels
    TE.(['r_all_' modelNames{mi}]) = rallPer(:, mi);
    TE.(['MSE_' modelNames{mi}]) = msePer(:, mi);
end
writetable(TE, fullfile('..', 'results', 'benchmark_per_experiment.csv'));
fprintf('\nWrote benchmark_results.csv, benchmark_results_cohorts.csv, benchmark_per_experiment.csv, benchmark_wilcoxon.csv to ../results/.\n');

fprintf('\nDone.\n');
