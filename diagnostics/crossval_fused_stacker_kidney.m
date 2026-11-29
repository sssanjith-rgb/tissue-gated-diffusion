% This file runs the best Skin blend again on Kidney to see if it works on a new organ.
% It matters because a blend that only works on Skin would not be trusted on other organs.
% crossval_fused_stacker_kidney.m
% Phase 3 Step 3: single-organ cross-validation of the V2 Stacked
% champion and the enhanced convex blend on the Kidney fold
% (heldOut = 3), to prove the architecture generalizes across
% distinct tissue microenvironments and is not biased toward Skin.
%
% This script runs the full V2 pipeline on Kidney, then the
% enhanced convex blend, in one go:
%
% PART 1 — V2 Stacked baseline on Kidney (same as
%   run_fused_stacker_baseline.m, but heldOut = 3):
%   Fits Full Ridge on all training experiments (lambda 10).
%   Fits standard Gated diffusion (gamma 1.0, grid mode, 2 starts).
%   Fits an out-of-fold Ridge on the training experiments excluding
%   the check set, so the check-set Ridge predictions are truly
%   out-of-fold.
%   Fits the per-gene stacking combiner on the held-in check set:
%   Y = w1 * Y_ridge + w2 * Y_diff + b, by per-gene ridge regression
%   with lambda 1.0 (penalty on w1 and w2, not the intercept).
%   Applies the combiner to the Kidney test set using the Full Ridge
%   and Gated test predictions.
%   Saves the workspace to ../results/v2_stacked_champion_kidney.mat.
%
% PART 2 — Enhanced convex blend on Kidney (same as
%   run_fused_stacker_enhanced.m, but on the Kidney champion):
%   Loads the Kidney champion workspace and the STRING adjacency.
%   Fits one convex weight w in [0, 1] per gene, pulled toward its
%   normalized STRING degree d, by the closed form
%   w = (sum((yd-yr)*(y-yr)) + lambda*d) / (sum((yd-yr)^2) + lambda),
%   clipped to [0, 1], computed vectorized over all 978 genes.
%   Applies the blend at each beta in [1.00, 0.20, 0.10, 0.05]:
%   Yhat = Y_ridge + beta * w * (Y_diff - Y_ridge).
%   Scores Ridge, V2 and the enhanced blend on the check set and
%   the Kidney test set, split All / Shared-Drug / Unseen-Drug.
%   Saves the workspace to ../results/v2_stacked_enhanced_kidney.mat.
%
% GATE CHECK: the winning model must beat Full Ridge on the Kidney
% test set by >= 0.005 in r_all with lower MSE, or the architecture
% is Skin-biased and Branch 3 applies.
%
% Run from the scripts folder. Diagnostic-fold only; this script
% never runs the full 9-organ benchmark.

clear; clc;

% This part picks Kidney as the held out organ and loads the real data.
% Kidney is a new test so the blend has to prove itself again from scratch.
heldOut = 3;  % Kidney
dataDir = '../data_real';
data = load_and_validate_data(dataDir);

testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
% This part builds the starting guess for this fold without letting test answers leak in.
% A clean start keeps the test fair.
% Build the leakage-free prior for this fold, then score every model on it.
priorsFold = compute_fold_priors(data, heldOut);
priorsTrain = priorsFold(:, trainIdx);
priorsTest = priorsFold(:, testIdx);
Ytrain = data.Y(:, trainIdx);
Ytest = data.Y(:, testIdx);

lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 0.0;
lambdaStack = 1.0;
lambdaEnh = 1.0;
betaVals = [1.00, 0.20, 0.10, 0.05];

% This part picks a small fit set and a separate check set that do not overlap.
% Keeping them apart stops the check from flattering a guess that already saw those rows.
% Fit sample and check set, mirroring check_model_fit.m so the check
% set is disjoint from the diffusion fit sample.
if numel(trainIdx) > maxFit
    samplePositions = unique(round(linspace(1, numel(trainIdx), maxFit)));
else
    samplePositions = 1:numel(trainIdx);
end
fitIdx = trainIdx(samplePositions);
Pfit = priorsTrain(:, samplePositions);
Yfit = data.Y(:, fitIdx);
cellFit = data.cellIdx(fitIdx);

allPos = 1:numel(trainIdx);
checkPos = setdiff(allPos, samplePositions);
checkPos = checkPos(unique(round(linspace(1, numel(checkPos), min(2000, numel(checkPos))))));
checkIdx = trainIdx(checkPos);
Pcheck = priorsTrain(:, checkPos);
Ycheck = data.Y(:, checkIdx);
cellCheck = data.cellIdx(checkIdx);
cellTest = data.cellIdx(testIdx);

fprintf('Kidney cross-validation. Fit sample %d, check set %d, test set %d (held-out %s)\n', ...
    numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});
fprintf('V2 Stacked baseline, lambdaVar %.2f, lambdaCorr %.2f, grid mode.\n', ...
    lambdaVar, lambdaCorr);

% This part marks each test and check case by whether its drug was seen in another organ.
% That split shows if the blend works for new drugs as well as for known ones.
% Cohort labels (Shared-Drug vs Unseen-Drug) for test and check sets.
[~, drugNum] = ismember(data.drugIDsAll, data.drugIDs);
drugOrganCount = accumarray([drugNum, data.organIdx], 1, ...
    [numel(data.drugIDs), numel(data.organs)]);
totalPerDrug = sum(drugOrganCount, 2);
testDrugNum = drugNum(testIdx);
inOther = totalPerDrug(testDrugNum) - drugOrganCount(testDrugNum, heldOut);
isSharedTest = inOther > 0;
fprintf('Test set: %d experiments, %d Shared-Drug, %d Unseen-Drug.\n', ...
    numel(testIdx), sum(isSharedTest), sum(~isSharedTest));
checkDrugNum = drugNum(checkIdx);
checkOrgan = data.organIdx(checkIdx);
inOtherCheck = totalPerDrug(checkDrugNum) - drugOrganCount(sub2ind(size(drugOrganCount), checkDrugNum, checkOrgan));
isSharedCheck = inOtherCheck > 0;
fprintf('Check set: %d experiments, %d Shared-Drug, %d Unseen-Drug.\n', ...
    numel(checkPos), sum(isSharedCheck), sum(~isSharedCheck));

% This part fits the plain Ridge guess that all the other guesses are judged against.
% It gives a steady base line so any gain from blending can be seen plainly.
% ---- Full Ridge (the benchmark anchor) ----
Xtrain = priorsTrain.';
YtrainT = Ytrain.';
WridgeFull = (Xtrain.' * Xtrain + lambdaRidge * eye(data.nGenes)) \ (Xtrain.' * YtrainT);
YhatRidgeTrain = (priorsTrain.' * WridgeFull).';
YhatRidgeTest = (priorsTest.' * WridgeFull).';
YhatRidgeCheck = (Pcheck.' * WridgeFull).';

% ---- Standard Gated diffusion (gamma 1.0, grid mode) ----
% This part fits the plain network guess on the training rows.
% It is the network half that the blend will mix with Ridge.
fprintf('\n--- Fitting standard Gated grid (gamma 1.0) ---\n');
[thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
fprintf('\nStandard Gated fit objective: %.6f\n', lossGated);
fprintf('Standard Gated theta: ');
fprintf('%.6g ', thetaGated);
fprintf('\n');

[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% This part fits a Ridge guess that never saw the check set.
% That clean Ridge guess is needed so the blend can be learned fairly.
% ---- Out-of-fold Ridge for the check set ----
oofPos = setdiff(allPos, checkPos);
Xoof = priorsTrain(:, oofPos).';
YoofT = data.Y(:, trainIdx(oofPos)).';
WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(data.nGenes)) \ (Xoof.' * YoofT);
YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';

% This part learns the per gene mix of Ridge and the network guess on the check set.
% It then uses that mix on the Kidney test set.
% ---- V2 Stacked Ridge + Gated Diffusion ----
fprintf('\n--- V2: Out-of-Fold Stacked Ridge + Gated ---\n');
nGenes = data.nGenes;
w1 = zeros(nGenes, 1);
w2 = zeros(nGenes, 1);
b = zeros(nGenes, 1);
for g = 1:nGenes
    x1 = YhatRidgeOOFCheck(g, :).';
    x2 = YhatGatedCheck(g, :).';
    y = Ycheck(g, :).';
    Xd = [x1, x2, ones(numel(y), 1)];
    P = diag([lambdaStack, lambdaStack, 0]);
    w = (Xd.' * Xd + P) \ (Xd.' * y);
    w1(g) = w(1);
    w2(g) = w(2);
    b(g) = w(3);
end
fprintf('Stacking weights: mean w1 %.4f, mean w2 %.4f, mean b %.4f.\n', ...
    mean(w1), mean(w2), mean(b));
fprintf('Stacking weights: fraction of genes with w2 > 0.1: %.3f.\n', ...
    mean(w2 > 0.1));
YhatStackedCheck = w1 .* YhatRidgeOOFCheck + w2 .* YhatGatedCheck + b;
YhatStackedTest = w1 .* YhatRidgeTest + w2 .* YhatGatedTest + b;

% This part prints the Part 1 scores on the check set and on the Kidney test set.
% It shows if the stacked blend beats Ridge and the plain network guess on Kidney.
% ---- Report Part 1 ----
fprintf('\n=== Held-in check set (%d experiments) ===\n', numel(checkPos));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeCheck, Ycheck, isSharedCheck);
score_cohort('Gated grid', YhatGatedCheck, Ycheck, isSharedCheck);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedCheck, Ycheck, isSharedCheck);

fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeTest, Ytest, isSharedTest);
score_cohort('Gated grid', YhatGatedTest, Ytest, isSharedTest);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedTest, Ytest, isSharedTest);

% This part saves the Kidney blend and its scores to a file.
% Saving it keeps the Kidney result so Part 2 can build on it without refitting.
% ---- Save the Kidney champion workspace ----
savePath = fullfile('..', 'results', 'v2_stacked_champion_kidney.mat');
save(savePath, 'w1', 'w2', 'b', 'thetaGated', 'lossGated', ...
    'YhatRidgeOOFCheck', 'YhatRidgeTest', 'YhatRidgeCheck', ...
    'YhatGatedCheck', 'YhatGatedTest', ...
    'YhatStackedCheck', 'YhatStackedTest', ...
    'Ycheck', 'Ytest', 'isSharedCheck', 'isSharedTest', ...
    'lambdaRidge', 'lambdaStack', 'heldOut', 'checkPos', 'testIdx');
fprintf('\nSaved Kidney champion workspace to %s\n', savePath);

% This part starts the second half which adds a gentler blend that leans on gene links.
% It builds on the Kidney blend saved above instead of starting over.
% ================= PART 2: Enhanced convex blend on Kidney =================
fprintf('\n=== Enhanced convex blend on Kidney ===\n');

% This part counts how many links each gene has in the gene network.
% Genes with many links get a bigger share of the network guess in the blend below.
% ---- Gene degrees from the STRING adjacency ----
adjPath = fullfile('..', 'data_real', 'adj_978.csv');
A = readmatrix(adjPath);
assert(size(A, 1) == size(A, 2), 'Adjacency must be square.');
assert(size(A, 1) == size(Ycheck, 1), 'Adjacency size must match the gene count.');
deg = sum(A, 2);
d = deg / max(deg);
fprintf('Gene degrees: min %.4f, median %.4f, max %.4f (normalized).\n', ...
    min(d), median(d), max(d));
fprintf('Genes with degree above 0.5: %d of %d.\n', sum(d > 0.5), numel(d));

% This part works out one blend weight per gene that leans toward well linked genes.
% The weight is kept between zero and one so the blend stays a fair mix.
% ---- Fit the convex degree-weighted stacking weights (vectorized) ----
delta = YhatGatedCheck - YhatRidgeOOFCheck;
resid = Ycheck - YhatRidgeOOFCheck;
num = sum(delta .* resid, 2) + lambdaEnh * d;
den = sum(delta .^ 2, 2) + lambdaEnh;
wDiff = min(max(num ./ den, 0), 1);
fprintf('Enhanced weights: mean w_diff %.4f, median %.4f, fraction at 0: %.3f, fraction at 1: %.3f.\n', ...
    mean(wDiff), median(wDiff), mean(wDiff == 0), mean(wDiff == 1));
fprintf('Mean w_diff for hubs (d > 0.5): %.4f; for isolated genes (d < 0.1): %.4f.\n', ...
    mean(wDiff(d > 0.5)), mean(wDiff(d < 0.1)));
fprintf('Correlation between w_diff and degree d: %.4f.\n', ...
    pearson_fusion(wDiff, d));

% This part tries the new blend at four strengths and makes guesses for check and test sets.
% Trying four strengths shows how much of the network guess helps and how much hurts.
% ---- Apply the convex blend at each beta ----
nBeta = numel(betaVals);
YhatEnhCheckAll = cell(1, nBeta);
YhatEnhTestAll = cell(1, nBeta);
for bi = 1:nBeta
    beta = betaVals(bi);
    wEff = beta * wDiff;
    YhatEnhCheckAll{bi} = (1 - wEff) .* YhatRidgeOOFCheck + wEff .* YhatGatedCheck;
    YhatEnhTestAll{bi} = (1 - wEff) .* YhatRidgeTest + wEff .* YhatGatedTest;
end

% This part prints the Part 2 scores on the check set and on the Kidney test set.
% It shows if the gentler blend beats the plain stacked blend on Kidney.
% ---- Report Part 2 ----
fprintf('\n=== Held-in check set (%d experiments) ===\n', size(Ycheck, 2));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeCheck, Ycheck, isSharedCheck);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedCheck, Ycheck, isSharedCheck);
for bi = 1:nBeta
    score_cohort(sprintf('Enhanced convex b=%.2f', betaVals(bi)), YhatEnhCheckAll{bi}, Ycheck, isSharedCheck);
end

fprintf('\n=== Held-out test set (Kidney, %d experiments) ===\n', size(Ytest, 2));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeTest, Ytest, isSharedTest);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedTest, Ytest, isSharedTest);
for bi = 1:nBeta
    score_cohort(sprintf('Enhanced convex b=%.2f', betaVals(bi)), YhatEnhTestAll{bi}, Ytest, isSharedTest);
end

% This part saves the enhanced Kidney blend and its scores to a file.
% Saving it keeps the final Kidney result ready to compare with Skin.
% ---- Save the Kidney enhanced workspace ----
savePathEnh = fullfile('..', 'results', 'v2_stacked_enhanced_kidney.mat');
YhatEnhCheck = YhatEnhCheckAll{1};
YhatEnhTest = YhatEnhTestAll{1};
save(savePathEnh, 'wDiff', 'd', 'deg', 'lambdaEnh', 'betaVals', ...
    'YhatEnhCheck', 'YhatEnhTest', 'YhatEnhCheckAll', 'YhatEnhTestAll');
fprintf('\nSaved Kidney enhanced workspace to %s\n', savePathEnh);

fprintf('\nDone.\n');

% This helper prints the scores for one guess on all cases and then split by drug group.
% It keeps the report in one place so every guess is scored the same way.
function score_cohort(name, Yhat, Ytrue, isShared)
% Prints All, Shared-Drug and Unseen-Drug metrics on one line each.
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

% This helper works out the error and match scores for one set of guesses.
% It looks at each case in turn and then averages the scores across all cases.
% MSE, mean correlation, precision at 20 and spread for one set of predictions.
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

% This helper works out how well two lists of numbers move together.
% It gives zero when one list is flat and has no ups and downs to match.
% Pearson correlation between two vectors, with 0 for a flat input.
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
