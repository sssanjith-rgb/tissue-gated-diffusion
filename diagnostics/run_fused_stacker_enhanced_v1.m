% This file is the first version of the safer blend, done one gene at a time.
% It matters because it showed the idea worked before the faster version replaced it.
%
% run_fused_stacker_enhanced.m
% Branch D follow-up: a convex, non-negative regularized stacking
% model that combines Full Ridge and Gated Diffusion, improving on
% the V2 Stacked champion. Two changes from V2:
%
% 1. CONVEX AND NON-NEGATIVE: each gene gets a single diffusion
%    weight w in [0, 1], so the prediction is
%    Yhat = (1 - w) * Y_ridge + w * Y_diff.
%    The weights sum to 1 and neither can go negative, so the blend
%    can never extrapolate past either base model the way V2's free
%    per-gene weights (mean w1 0.7057, w2 0.1957, but with large
%    per-gene swings) and the meta-learner's wild weights (Ridge
%    -4.9003, V1 6.2112) could. Convexity is what keeps the blend
%    stable on a held-out organ.
%
% 2. GENE-SPECIFIC DEGREE WEIGHTING: the regularization pulls each
%    gene's w toward its STRING graph connectivity. Let deg be the
%    weighted degree of a gene in the STRING adjacency A and
%    d = deg / max(deg) in [0, 1]. Hubs (d near 1) are encouraged to
%    lean on diffusion, isolated genes (d near 0) are encouraged to
%    lean on Ridge. The per-gene fit minimizes
%    sum((y - yr - w*(yd - yr))^2) + lambda * (w - d)^2
%    over the held-in check set, which has the closed form
%    w = (sum((yd-yr)*(y-yr)) + lambda*d) / (sum((yd-yr)^2) + lambda),
%    clipped to [0, 1]. lambda is 1.0, the same as V2's stacking
%    penalty, so the comparison is matched.
%
% This script does NOT refit Ridge or Gated. It loads the base
% predictions from ../results/v2_stacked_champion.mat (saved by
% run_fused_stacker_baseline.m) and the adjacency from
% ../data_real/adj_978.csv, fits the convex degree-weighted weights
% on the check set, applies them to the Skin test set, and scores
% Full Ridge, V2 Stacked and the enhanced blend side by side.
%
% Run from the scripts folder, after run_fused_stacker_baseline.m
% has saved v2_stacked_champion.mat. Diagnostic-fold only; this
% script never runs the full 9-organ benchmark.

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

lambdaEnh = 1.0;

% ---- Load the champion workspace ----
% This part loads the saved V2 results, so this script does not have to refit the base models.
champPath = fullfile('..', 'results', 'v2_stacked_champion.mat');
if ~exist(champPath, 'file')
    error('Champion file not found: %s. Run run_fused_stacker_baseline.m first.', champPath);
end
S = load(champPath);
YhatRidgeOOFCheck = S.YhatRidgeOOFCheck;
YhatRidgeTest = S.YhatRidgeTest;
YhatRidgeCheck = S.YhatRidgeCheck;
YhatGatedCheck = S.YhatGatedCheck;
YhatGatedTest = S.YhatGatedTest;
YhatStackedCheck = S.YhatStackedCheck;
YhatStackedTest = S.YhatStackedTest;
Ycheck = S.Ycheck;
Ytest = S.Ytest;
isSharedCheck = S.isSharedCheck;
isSharedTest = S.isSharedTest;
fprintf('Loaded champion workspace from %s\n', champPath);
fprintf('Check set %d experiments, test set %d experiments.\n', ...
    size(Ycheck, 2), size(Ytest, 2));

% ---- Gene degrees from the STRING adjacency ----
% This part counts how many links each gene has in the network, so well linked genes can lean more on the spread out guess.
adjPath = fullfile('..', 'data_real', 'adj_978.csv');
A = readmatrix(adjPath);
assert(size(A, 1) == size(A, 2), 'Adjacency must be square.');
assert(size(A, 1) == size(Ycheck, 1), 'Adjacency size must match the gene count.');
deg = sum(A, 2);
d = deg / max(deg);
fprintf('Gene degrees: min %.4f, median %.4f, max %.4f (normalized).\n', ...
    min(d), median(d), max(d));
fprintf('Genes with degree above 0.5: %d of %d.\n', sum(d > 0.5), numel(d));

% ---- Fit the convex degree-weighted stacking weights ----
% This part picks one blend weight per gene from the check group, pulled toward how well linked the gene is.
% It goes gene by gene, which is slower than the newer version.
% Per gene, fit w in [0, 1] on the check set:
%   w = (sum((yd-yr)*(y-yr)) + lambda*d) / (sum((yd-yr)^2) + lambda)
% using the out-of-fold Ridge check predictions and the Gated check
% predictions, then clip to [0, 1].
nGenes = size(Ycheck, 1);
wDiff = zeros(nGenes, 1);
for g = 1:nGenes
    yr = YhatRidgeOOFCheck(g, :).';
    yd = YhatGatedCheck(g, :).';
    y = Ycheck(g, :).';
    delta = yd - yr;
    num = sum(delta .* (y - yr)) + lambdaEnh * d(g);
    den = sum(delta .^ 2) + lambdaEnh;
    w = num / den;
    wDiff(g) = min(max(w, 0), 1);
end
fprintf('Enhanced weights: mean w_diff %.4f, median %.4f, fraction at 0: %.3f, fraction at 1: %.3f.\n', ...
    mean(wDiff), median(wDiff), mean(wDiff == 0), mean(wDiff == 1));
fprintf('Mean w_diff for hubs (d > 0.5): %.4f; for isolated genes (d < 0.1): %.4f.\n', ...
    mean(wDiff(d > 0.5)), mean(wDiff(d < 0.1)));
fprintf('Correlation between w_diff and degree d: %.4f.\n', ...
    pearson_fusion(wDiff, d));

% Apply the convex blend. On the check set the Ridge side uses the
% out-of-fold Ridge predictions; on the test set it uses Full Ridge.
% This part mixes the Ridge and Gated guesses with the weights just fitted, so each gene gets one final guess.
YhatEnhCheck = (1 - wDiff) .* YhatRidgeOOFCheck + wDiff .* YhatGatedCheck;
YhatEnhTest = (1 - wDiff) .* YhatRidgeTest + wDiff .* YhatGatedTest;

% ---- Report ----
% This part prints the scores for each model on the check group and on the held out organ.
fprintf('\n=== Held-in check set (%d experiments) ===\n', size(Ycheck, 2));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeCheck, Ycheck, isSharedCheck);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedCheck, Ycheck, isSharedCheck);
score_cohort('Enhanced convex stack', YhatEnhCheck, Ycheck, isSharedCheck);

fprintf('\n=== Held-out test set (Skin, %d experiments) ===\n', size(Ytest, 2));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeTest, Ytest, isSharedTest);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedTest, Ytest, isSharedTest);
score_cohort('Enhanced convex stack', YhatEnhTest, Ytest, isSharedTest);

% ---- Save the enhanced workspace ----
% This part writes the blend weights and the new guesses to a file, so later scripts can load them.
savePath = fullfile('..', 'results', 'v2_stacked_enhanced.mat');
save(savePath, 'wDiff', 'd', 'deg', 'lambdaEnh', ...
    'YhatEnhCheck', 'YhatEnhTest');
fprintf('\nSaved enhanced workspace to %s\n', savePath);

fprintf('\nDone.\n');

function score_cohort(name, Yhat, Ytrue, isShared)
% Prints All, Shared-Drug and Unseen-Drug metrics on one line each.
% This small tool prints the scores for one model, split by drug type, so the table is easy to read.
[mseA, rA, pA, sA] = metrics_fusion(Yhat, Ytrue);
fprintf('%-28s %8.6f %8.4f %8.4f %8.4f\n', name, mseA, rA, pA, sA);
if any(isShared)
    [mseS, rS, pS, sS] = metrics_fusion(Yhat(:, isShared), Ytrue(:, isShared));
    fprintf('%-28s %8.6f %8.4f %8.4f %8.4f\n', [name, ' (Shared)'], mseS, rS, pS, sS);
end
if any(~isShared)
    [mseU, rU, pU, sU] = metrics_fusion(Yhat(:, ~isShared), Ytrue(:, ~isShared));
    fprintf('%-28s %8.6f %8.4f %8.4f %8.4f\n', [name, ' (Unseen)'], mseU, rU, pU, sU);
end
end

% MSE, mean correlation, precision at 20 and spread for one set of predictions.
% This small tool works out the four scores for one set of guesses.
function [mse, rAll, prec20, spread] = metrics_fusion(Yhat, Ytrue)
err = Yhat - Ytrue;
mse = mean(err(:).^2);
nExp = size(Ytrue, 2);
rAll = 0;
prec20 = 0;
sHat = 0;
sTrue = 0;
for j = 1:nExp
    y = Ytrue(:, j);
    yh = Yhat(:, j);
    rAll = rAll + pearson_fusion(yh, y);
    [~, oT] = sort(abs(y), 'descend');
    [~, oH] = sort(abs(yh), 'descend');
    prec20 = prec20 + numel(intersect(oT(1:20), oH(1:20))) / 20;
    sHat = sHat + std(yh);
    sTrue = sTrue + std(y);
end
rAll = rAll / nExp;
prec20 = prec20 / nExp;
spread = sHat / sTrue;
end

% Pearson correlation between two vectors, with 0 for a flat input.
% This small tool measures how well two lists of numbers move together.
function r = pearson_fusion(a, b)
a = a(:);
b = b(:);
ac = a - mean(a);
bc = b - mean(b);
den = sqrt(sum(ac .^ 2)) * sqrt(sum(bc .^ 2));
if den == 0
    r = 0;
else
    r = sum(ac .* bc) / den;
end
end
