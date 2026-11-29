% This file turns the test results into four pictures that show which model did best.
% The pictures make the scores easy to see at a glance instead of reading rows of numbers.
% make_benchmark_figures.m
% Figures for the full 9-organ benchmark, from the CSVs in ../results/.
% Reads benchmark_results.csv (mean across 9 organs) and
% benchmark_results_cohorts.csv (per-organ, per-cohort). Saves 4 figures
% as PNG at 300 DPI with large fonts and clear labels, into ../results/.
% Figure 1: mean r_deg50 and r_all by model (grouped bars).
% Figure 2: mean MSE by model (bars, lower is better).
% Figure 3: per-organ test r_deg50, all 8 models (grouped bars).
% Figure 4: unseen-drug test r_deg50 by model (bars).
% MATLAB only. No Google Drive.

% This step reads the two result tables and puts the models in best first order.
% The order stays the same in every picture so the pictures can be compared.
resDir = fullfile('..', 'results');
T = readtable(fullfile(resDir, 'benchmark_results.csv'));
TC = readtable(fullfile(resDir, 'benchmark_results_cohorts.csv'));
models = T.Model;
nM = numel(models);
% Order models by composite (best first) for consistent plotting.
[~, ord] = sort(T.composite, 'descend');
models = models(ord);
mMSE = T.MSE(ord);
mRall = T.r_all(ord);
mRdeg = T.r_deg50(ord);
mPrec = T.prec20(ord);
% Colours: one per model, colourblind-friendly, high contrast.
cols = [0.1216 0.4667 0.7059; 0.1725 0.6275 0.1725; 0.8392 0.1529 0.1569; ...
        0.5804 0.4039 0.7412; 1.0000 0.4980 0.0549; 0.5490 0.3373 0.2941; ...
        0.8902 0.4667 0.7608; 0.4980 0.4980 0.4980];
set(0, 'DefaultAxesFontSize', 14);
set(0, 'DefaultAxesFontName', 'Arial');
set(0, 'DefaultTextFontSize', 14);

% ---- Figure 1: mean r_deg50 and r_all by model ----
% One bar per model, so the ranking is easy to read.
fig1 = figure('Visible', 'off', 'Position', [100 100 1000 600]);
b = bar([mRdeg, mRall], 'grouped');
b(1).FaceColor = [0.1216 0.4667 0.7059];
b(2).FaceColor = [0.1725 0.6275 0.1725];
set(gca, 'XTickLabel', models, 'FontSize', 14);
ylabel('Correlation', 'FontSize', 16);
title('Mean test correlation across all 9 organs', 'FontSize', 18);
legend({'r\_deg50 (top-50 DEG genes)', 'r\_all (all 978 genes)'}, 'Location', 'northwest', 'FontSize', 13);
ylim([0 0.75]);
grid on;
print(fig1, fullfile(resDir, 'fig1_mean_correlation.png'), '-dpng', '-r300');
close(fig1);
fprintf('Wrote fig1_mean_correlation.png\n');

% ---- Figure 2: mean MSE by model ----
% This picture shows the average error for each model.
% Shorter bars are better here because less error means closer guesses.
fig2 = figure('Visible', 'off', 'Position', [100 100 1000 600]);
bar(mMSE, 'FaceColor', [0.8392 0.1529 0.1569]);
set(gca, 'XTickLabel', models, 'FontSize', 14);
ylabel('Mean squared error (lower is better)', 'FontSize', 16);
title('Mean test MSE across all 9 organs', 'FontSize', 18);
ylim([0 1.4]);
grid on;
print(fig2, fullfile(resDir, 'fig2_mean_mse.png'), '-dpng', '-r300');
close(fig2);
fprintf('Wrote fig2_mean_mse.png\n');

% ---- Figure 3: per-organ test r_deg50 ----
% One line per model across the nine organs, so the hard organs stand out.
organs = {'Skin', 'Lung', 'Kidney', 'Liver', 'Colon', 'Breast', 'Brain', 'Prostate', 'Blood'};
nO = numel(organs);
rdegOrg = zeros(nO, nM);
% Walk through the organs and pull each model's score for that organ.
for oi = 1:nO
    for mi = 1:nM
        row = strcmp(TC.Organ, organs{oi}) & strcmp(TC.Model, models{mi}) & strcmp(TC.Cohort, 'All');
        rdegOrg(oi, mi) = TC.r_deg50(row);
    end
end
fig3 = figure('Visible', 'off', 'Position', [100 100 1200 650]);
b3 = bar(rdegOrg, 'grouped');
for mi = 1:nM
    b3(mi).FaceColor = cols(mi, :);
end
set(gca, 'XTickLabel', organs, 'FontSize', 14);
ylabel('Test r\_deg50', 'FontSize', 16);
title('Test r\_deg50 by organ and model', 'FontSize', 18);
legend(models, 'Location', 'eastoutside', 'FontSize', 12);
ylim([0 0.8]);
grid on;
print(fig3, fullfile(resDir, 'fig3_per_organ_rdeg50.png'), '-dpng', '-r300');
close(fig3);
fprintf('Wrote fig3_per_organ_rdeg50.png\n');

% ---- Figure 4: unseen-drug test r_deg50 by model ----
% This picture shows how each model did on drugs it had never seen before.
% It is the hardest test because the model gets no past example to lean on.
rdegUn = zeros(1, nM);
for mi = 1:nM
    rows = strcmp(TC.Model, models{mi}) & strcmp(TC.Cohort, 'Unseen');
    vals = TC.r_deg50(rows);
    rdegUn(mi) = mean(vals, 'omitnan');
end
fig4 = figure('Visible', 'off', 'Position', [100 100 1000 600]);
bar(rdegUn, 'FaceColor', [0.5804 0.4039 0.7412]);
set(gca, 'XTickLabel', models, 'FontSize', 14);
ylabel('Mean unseen-drug test r\_deg50', 'FontSize', 16);
title('Zero-shot unseen-drug r\_deg50 across organs', 'FontSize', 18);
ylim([0 0.8]);
grid on;
print(fig4, fullfile(resDir, 'fig4_unseen_rdeg50.png'), '-dpng', '-r300');
close(fig4);
fprintf('Wrote fig4_unseen_rdeg50.png\n');

fprintf('\nDone. All 4 figures saved to %s at 300 DPI.\n', resDir);
