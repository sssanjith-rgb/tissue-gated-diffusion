% This file checks how big the win over Ridge really is and if it holds in every organ.
% It matters because a tiny p value alone can look strong when the real gain is small.
% check_wilcoxon_effect_size.m
% Wilcoxon effect sizes + per-organ sign check for the full 9-organ benchmark.
% The Wilcoxon p-values in benchmark_wilcoxon.csv are so small (down to
% 1e-323) that a reviewer will dismiss them as a big-n artifact: with
% 69,563 experiments almost any difference is "significant". This script
% puts the SIZE of the gain next to each p-value and adds a simple
% per-organ sign check, so the win is judged on its size and its
% consistency, not on the p-value alone.
%
% Effect size 1 (metric units): the median and mean per-experiment paired
% difference vs Ridge, for r_all and for MSE. These are in the units of
% the metric itself, so a reviewer can read them directly.
% Effect size 2 (standardized): the matched-pairs rank-biserial
% correlation r_rb = (nPos - nNeg) / (nPos + nNeg), where nPos and nNeg
% are the counts of positive and negative paired differences (zeros
% excluded). It runs from -1 to 1 and is the natural effect size for a
% Wilcoxon signed-rank test.
% Sign check: for each of the 9 organs, does the model's mean r_all /
% r_deg50 / MSE beat Ridge on that organ? Counts how many of 9 organs
% move the same way. A win that is 9/9 on every metric is not a big-n
% artifact; a win that is 5/9 is.
%
% Loads octave/results/benchmark_full.mat (no refitting). Saves
% benchmark_effect_size_signcheck.csv and fig14_effect_size_signcheck.png
% (300 DPI) to ../results/. Run from the scripts folder.

clear; clc;
load(fullfile('..', 'results', 'benchmark_full.mat'));
nFolds = numel(evalOrgans);
nModels = numel(modelNames);
fprintf('\nLoaded benchmark_full.mat: %d folds, %d models.\n', nFolds, nModels);

% This part lines up each guess with Ridge case by case across all nine organs.
% Lining them up case by case shows the true size of the gain for each guess.
% ---- Per-experiment paired differences vs Ridge (all 9 folds) ----
rallRidgeAll = horzcat(perExpRall{:, 1});
mseRidgeAll = horzcat(perExpMSE{:, 1});
N = numel(rallRidgeAll);
fprintf('Paired experiments: %d.\n', N);

% This part counts in how many of the nine organs each guess beats Ridge.
% A win in nine out of nine organs is far more convincing than a win in only five.
% ---- Per-organ sign check (All cohort means) ----
% benchRall / benchRdeg / benchMSE are nFolds x nModels matrices.
fprintf('\n=== Per-organ sign check (model beats Ridge on that organ?) ===\n');
fprintf('%-12s %10s %10s %10s\n', 'Model', 'r_all', 'r_deg50', 'MSE');
signRall = zeros(1, nModels);
signRdeg = zeros(1, nModels);
signMSE = zeros(1, nModels);
for mi = 2:nModels
    signRall(mi) = sum(benchRall(:, mi) > benchRall(:, 1));
    signRdeg(mi) = sum(benchRdeg(:, mi) > benchRdeg(:, 1));
    signMSE(mi) = sum(benchMSE(:, mi) < benchMSE(:, 1));  % lower MSE is better
    fprintf('%-12s %7d/9 %7d/9 %7d/9\n', modelNames{mi}, signRall(mi), signRdeg(mi), signMSE(mi));
end

% This part works out the middle gain and a rank based size for each guess next to its p value.
% Putting size next to the p value keeps the judgment on how much better the guess is.
% ---- Effect sizes + Wilcoxon p-values (recomputed to confirm) ----
fprintf('\n=== Effect size next to each Wilcoxon p-value (per-experiment, all 9 folds) ===\n');
fprintf('%-12s %10s %10s %10s %12s | %10s %10s %10s %12s\n', 'Model', 'med dRall', 'mean dRall', 'r_rb rall', 'p rall', 'med dMSE', 'mean dMSE', 'r_rb MSE', 'p MSE');
medDRall = NaN(1, nModels); meanDRall = NaN(1, nModels); rbRall = NaN(1, nModels);
medDMSE = NaN(1, nModels); meanDMSE = NaN(1, nModels); rbMSE = NaN(1, nModels);
pRall = NaN(1, nModels); pMSE = NaN(1, nModels);
for mi = 2:nModels
    rallModelAll = horzcat(perExpRall{:, mi});
    mseModelAll = horzcat(perExpMSE{:, mi});
    dR = rallModelAll - rallRidgeAll;
    dM = mseModelAll - mseRidgeAll;
    medDRall(mi) = median(dR); meanDRall(mi) = mean(dR);
    medDMSE(mi) = median(dM); meanDMSE(mi) = mean(dM);
    % Rank-biserial: (nPos - nNeg) / (nPos + nNeg), zeros excluded.
    nPosR = sum(dR > 0); nNegR = sum(dR < 0);
    nPosM = sum(dM < 0); nNegM = sum(dM > 0);  % for MSE, a negative difference is an improvement
    rbRall(mi) = (nPosR - nNegR) / (nPosR + nNegR);
    rbMSE(mi) = (nPosM - nNegM) / (nPosM + nNegM);
    [pR, ~, ~] = signrank(rallModelAll, rallRidgeAll);
    [pM, ~, ~] = signrank(mseModelAll, mseRidgeAll);
    pRall(mi) = pR; pMSE(mi) = pM;
    fprintf('%-12s %10.4f %10.4f %10.4f %12.4g | %10.4f %10.4f %10.4f %12.4g\n', ...
        modelNames{mi}, medDRall(mi), meanDRall(mi), rbRall(mi), pR, medDMSE(mi), meanDMSE(mi), rbMSE(mi), pM);
end
fprintf('\nRead the medians, not the p-values: a median per-experiment r_all gain of +0.01 is small, and the sign check shows whether it holds organ by organ.\n');

% This part saves all the effect sizes and organ counts into a table file.
% Saving the table keeps the numbers so they can be checked again later.
% ---- Save CSV ----
T = table(modelNames', repmat(N, nModels, 1), medDRall', meanDRall', rbRall', pRall', ...
    medDMSE', meanDMSE', rbMSE', pMSE', signRall', signRdeg', signMSE', ...
    'VariableNames', {'Model', 'N_paired', 'median_d_r_all', 'mean_d_r_all', 'rank_biserial_r_all', 'p_r_all_vs_Ridge', ...
    'median_d_MSE', 'mean_d_MSE', 'rank_biserial_MSE', 'p_MSE_vs_Ridge', ...
    'organs_improve_r_all', 'organs_improve_r_deg50', 'organs_improve_MSE'});
writetable(T, fullfile('..', 'results', 'benchmark_effect_size_signcheck.csv'));
fprintf('\nWrote benchmark_effect_size_signcheck.csv to ../results/.\n');

% This part draws a picture with the size of each win on one side and the organ counts on the other.
% A picture makes it easy to see at a glance which wins are big and which hold up everywhere.
% ---- Figure 14: effect size (left) + sign check (right) ----
% This part draws the bars for the middle gain of each guess.
% It writes the p value next to each bar so size and p value sit side by side.
% Left panel: median per-experiment r_all gain vs Ridge, one bar per model,
% with the Wilcoxon p-value written next to each bar. Right panel: the
% per-organ sign check, bars showing how many of 9 organs improve on
% r_all and on r_deg50 for each model.
models7 = modelNames(2:end);
n7 = numel(models7);
fig = figure('Visible', 'off', 'Position', [100, 100, 1400, 700]);
set(fig, 'Color', 'w');
% Left panel
subplot(1, 2, 1);
y = medDRall(2:end);
colors = repmat([0.2, 0.4, 0.8], n7, 1);
colors(strcmp(models7, 'PathC'), :) = [0.1, 0.6, 0.2];
colors(strcmp(models7, 'Gated'), :) = [0.8, 0.2, 0.2];
barh(y, 'FaceColor', 'flat', 'CData', colors);
hold on;
xline(0, 'k-', 'LineWidth', 1);
for i = 1:n7
    text(y(i) + 0.001, i, sprintf('p = %.2g', pRall(i+1)), 'FontSize', 11, 'VerticalAlignment', 'middle');
end
set(gca, 'YTick', 1:n7, 'YTickLabel', models7, 'FontSize', 12);
xlabel('Median per-experiment r_all gain vs Ridge', 'FontSize', 13);
title('Effect size: how big is the win?', 'FontSize', 15);
xlim([min(y) - 0.01, max(y) + 0.03]);
hold off;
% This part draws the bars for how many organs improve for each guess.
% It marks nine out of nine so a full win is easy to spot.
% Right panel
subplot(1, 2, 2);
x = 1:n7;
b = bar([signRall(2:end)', signRdeg(2:end)'], 'grouped');
b(1).FaceColor = [0.2, 0.4, 0.8];
b(2).FaceColor = [0.9, 0.5, 0.1];
hold on;
yline(9, 'k--', 'LineWidth', 1);
for i = 1:n7
    text(i - 0.15, signRall(i+1) + 0.3, sprintf('%d/9', signRall(i+1)), 'FontSize', 11, 'HorizontalAlignment', 'center');
    text(i + 0.15, signRdeg(i+1) + 0.3, sprintf('%d/9', signRdeg(i+1)), 'FontSize', 11, 'HorizontalAlignment', 'center');
end
set(gca, 'XTick', 1:n7, 'XTickLabel', models7, 'FontSize', 12, 'XTickLabelRotation', 30);
ylabel('Organs improving vs Ridge (of 9)', 'FontSize', 13);
ylim([0, 10.5]);
legend({'r_all', 'r_deg50'}, 'Location', 'northwest', 'FontSize', 12);
title('Sign check: does the win hold organ by organ?', 'FontSize', 15);
hold off;
sgtitle('Figure 14. The win is small but real: effect size and per-organ sign check vs Ridge', 'FontSize', 16, 'FontWeight', 'bold');
set(fig, 'PaperPositionMode', 'auto');
% Save the figure so it can go straight into the paper.
print(fig, fullfile('..', 'results', 'fig14_effect_size_signcheck.png'), '-dpng', '-r300');
close(fig);
fprintf('Wrote fig14_effect_size_signcheck.png (300 DPI) to ../results/.\n');

fprintf('\nDone.\n');
