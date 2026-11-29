% This file tries three new ways to mix Ridge with the gene network guess on Skin.
% It matters because a better mix could beat the plain Ridge guess that sets the bar.
% check_ridge_graph_fusion.m
% Phase 2 Final Push, next diagnostic (diagnostic fold only, full
% 9-organ benchmark stays gated): three structural fusion variants
% built on the best performer so far, Ridge-Residual Gated
% (Skin test r_all 0.2305), tested against Full Ridge (0.2360).
% Run from the scripts folder. Uses lambdaVar = 0, lambdaCorr = 0,
% and a 5k fit sample on the Skin fold, so it should run in ~10 min.
%
% Variant 1, Graph-Smoothed Ridge: apply the tissue-gated spectral
% diffusion operator directly to Full Ridge's predictions, with a
% residual skip connection (1-alpha) * Y_ridge + alpha * Diffusion
% (Y_ridge), so the STRING network denoises Ridge's linear estimates.
% alpha is tested at 0.25, 0.5 and 0.75.
%
% Variant 2, Out-of-Fold Stacked Ridge + Gated Diffusion: fit a
% regularized stacking combiner (per-gene weights w1 * Y_ridge +
% w2 * Y_diff + b) on the held-in check set, where the Ridge check
% predictions come from a Ridge fit that excludes the check set
% (true out-of-fold) and the Gated check predictions come from the
% 5k fit sample (the check set is disjoint from it). The combiner
% is then applied to the test set using the Full Ridge and Gated
% test predictions, so diffusion only adds weight on genes where
% topology genuinely improves prediction.
%
% Variant 3, Per-Cell-Line Intercept + Ridge-Residual: center the
% training responses by cell-line mean expression before fitting
% Ridge and the residual diffusion, then restore the target
% baseline (data.baseline for the test cell line) at test time.
%
% Metrics (r_all, precision@20, MSE, spread) are reported on the
% check set and the Skin test set, split by Shared-Drug vs
% Unseen-Drug cohorts. The full benchmark stays gated until one
% of these beats Full Ridge (0.2360 / 0.0904) on the test set.

clear; clc;

dataDir = '../data_real';
data = load_and_validate_data(dataDir);

heldOut = 1;  % Skin
testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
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

fprintf('Fit sample %d, check set %d, test set %d (held-out %s)\n', ...
    numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});
fprintf('Ridge graph fusion diagnostic, lambdaVar %.2f, lambdaCorr %.2f, grid mode.\n', ...
    lambdaVar, lambdaCorr);

% This part marks each test case by whether its drug was seen in another organ.
% That split shows if a guess works for new drugs as well as for known ones.
% Cohort labels for the test set (Shared-Drug vs Unseen-Drug).
[~, drugNum] = ismember(data.drugIDsAll, data.drugIDs);
drugOrganCount = accumarray([drugNum, data.organIdx], 1, ...
    [numel(data.drugIDs), numel(data.organs)]);
totalPerDrug = sum(drugOrganCount, 2);
testDrugNum = drugNum(testIdx);
inOther = totalPerDrug(testDrugNum) - drugOrganCount(testDrugNum, heldOut);
isSharedTest = inOther > 0;
fprintf('Test set: %d experiments, %d Shared-Drug, %d Unseen-Drug.\n', ...
    numel(testIdx), sum(isSharedTest), sum(~isSharedTest));
% This part marks each check case by whether its drug was seen in another organ.
% That split shows if a guess works for new drugs as well as for known ones.
% Cohort labels for the check set (same rule, within the training set).
% NOTE (fixed 2026-11-26): drugOrganCount(checkDrugNum, organVec) with
% two vectors returns a full matrix, not element-wise values, which
% made isSharedCheck a 2000x2000 logical matrix and crashed
% score_cohort. Use sub2ind for the element-wise lookup.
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

% This part fits the network guess on what Ridge got wrong.
% It tries to catch the part of the answer that the plain line guess missed.
% ---- Ridge-Residual Gated (the best performer so far) ----
Rfull = zeros(size(data.Y));
Rfull(:, trainIdx) = Ytrain - YhatRidgeTrain;
Rfull(:, testIdx) = Ytest - YhatRidgeTest;
dataRes = data;
dataRes.Y = Rfull;
resPriorsFold = compute_fold_priors(dataRes, heldOut);
resPriorsTrain = resPriorsFold(:, trainIdx);
resPriorsTest = resPriorsFold(:, testIdx);
resPriorsCheck = resPriorsFold(:, checkIdx);

fprintf('\n--- Fitting residual Gated grid (gamma 1.0) ---\n');
[thetaResGated, lossResGated] = train_diffusion_params(dataRes, trainIdx, resPriorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
fprintf('\n--- Fitting standard Gated grid (gamma 1.0, for reference) ---\n');
[thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
fprintf('\nResidual fit objective: Gated %.6f; standard Gated %.6f\n', ...
    lossResGated, lossGated);

[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);

YhatResGatedCheck = predict_diffusion_batch(resPriorsCheck, Vgated, lamGated, cellCheck, thetaResGated);
YhatResGatedTest = predict_diffusion_batch(resPriorsTest, Vgated, lamGated, cellTest, thetaResGated);
YhatRidgeResGatedCheck = YhatRidgeCheck + YhatResGatedCheck;
YhatRidgeResGatedTest = YhatRidgeTest + YhatResGatedTest;

YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% This part smooths the Ridge guess through the gene network and keeps part of the plain guess.
% Trying three amounts of smoothing shows how much help the network gives.
% ---- Variant 1: Graph-Smoothed Ridge ----
% Smooths Ridge predictions through the graph, keeping part of the original.
% Diffuse the Ridge predictions themselves through the gated
% spectral operator (using the fitted Gated theta), then blend
% with the raw Ridge predictions via a skip connection.
fprintf('\n--- Variant 1: Graph-Smoothed Ridge ---\n');
YhatDiffRidgeCheck = predict_diffusion_batch(YhatRidgeCheck, Vgated, lamGated, cellCheck, thetaGated);
YhatDiffRidgeTest = predict_diffusion_batch(YhatRidgeTest, Vgated, lamGated, cellTest, thetaGated);
alphas = [0.25, 0.5, 0.75];
YhatSmoothCheck = cell(1, numel(alphas));
YhatSmoothTest = cell(1, numel(alphas));
for ai = 1:numel(alphas)
    a = alphas(ai);
    YhatSmoothCheck{ai} = (1 - a) * YhatRidgeCheck + a * YhatDiffRidgeCheck;
    YhatSmoothTest{ai} = (1 - a) * YhatRidgeTest + a * YhatDiffRidgeTest;
end

% This part learns a mix of Ridge and the network guess from the check set.
% It uses a Ridge fit that never saw the check set so the mix is learned fairly.
% ---- Variant 2: Out-of-Fold Stacked Ridge + Gated Diffusion ----
% Learns weights that mix Ridge and diffusion on the check set, then applies them.
% Ridge check predictions must be truly out-of-fold, so fit a
% Ridge that excludes the check set and predict the check set
% with it. Gated check predictions are already out-of-fold
% (the check set is disjoint from the 5k fit sample).
fprintf('\n--- Variant 2: Out-of-Fold Stacked Ridge + Gated ---\n');
oofPos = setdiff(allPos, checkPos);
Xoof = priorsTrain(:, oofPos).';
YoofT = data.Y(:, trainIdx(oofPos)).';
WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(data.nGenes)) \ (Xoof.' * YoofT);
YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';
% Fit the per-gene stacking combiner on the check set by
% regularized least squares (ridge, lambda 1.0): for each gene g,
% Y(g,:) ~ w1_g * Y_ridge(g,:) + w2_g * Y_diff(g,:) + b_g.
lambdaStack = 1.0;
nGenes = data.nGenes;
w1 = zeros(nGenes, 1);
w2 = zeros(nGenes, 1);
b = zeros(nGenes, 1);
for g = 1:nGenes
    x1 = YhatRidgeOOFCheck(g, :).';
    x2 = YhatGatedCheck(g, :).';
    y = Ycheck(g, :).';
    Xd = [x1, x2, ones(numel(y), 1)];
    % Ridge penalty on w1 and w2 only, not on the intercept.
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
% Apply the combiner to the test set (Full Ridge + Gated test preds).
YhatStackedTest = w1 .* YhatRidgeTest + w2 .* YhatGatedTest + b;
% And to the check set for reference (using the OOF Ridge preds).
YhatStackedCheck = w1 .* YhatRidgeOOFCheck + w2 .* YhatGatedCheck + b;

% This part takes out each cell line average before fitting and puts it back later.
% That step keeps cell line habits from hiding the drug effect itself.
% ---- Variant 3: Per-Cell-Line Intercept + Ridge-Residual ----
% Centers by cell-line mean before fitting, then restores the target baseline.
% Center the training responses by cell-line mean, fit Ridge and
% the residual diffusion on the centered responses, then restore
% the target baseline (data.baseline for the test cell line) at
% test time.
fprintf('\n--- Variant 3: Per-Cell-Line Intercept + Ridge-Residual ---\n');
cellTrain = data.cellIdx(trainIdx);
muCell = zeros(nGenes, data.nCells);
for c = 1:data.nCells
    cols = (cellTrain == c);
    if any(cols)
        muCell(:, c) = mean(Ytrain(:, cols), 2);
    end
end
YtrainCentered = Ytrain - muCell(:, cellTrain);
% Ridge on centered responses.
YtrainCenteredT = YtrainCentered.';
WridgeC = (Xtrain.' * Xtrain + lambdaRidge * eye(nGenes)) \ (Xtrain.' * YtrainCenteredT);
YhatRidgeCTrain = (priorsTrain.' * WridgeC).';
YhatRidgeCCheck = (Pcheck.' * WridgeC).';
YhatRidgeCTest = (priorsTest.' * WridgeC).';
% Centered residuals for the diffusion fit.
Rcentered = zeros(size(data.Y));
Rcentered(:, trainIdx) = YtrainCentered - YhatRidgeCTrain;
% Test residuals use the known test truth (evaluation only).
Rcentered(:, testIdx) = Ytest - YhatRidgeCTest;
dataC = data;
dataC.Y = Rcentered;
resCPriorsFold = compute_fold_priors(dataC, heldOut);
resCPriorsTrain = resCPriorsFold(:, trainIdx);
resCPriorsTest = resCPriorsFold(:, testIdx);
resCPriorsCheck = resCPriorsFold(:, checkIdx);
[thetaResC, lossResC] = train_diffusion_params(dataC, trainIdx, resCPriorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
fprintf('Centered residual fit objective: Gated %.6f\n', lossResC);
YhatResCCheck = predict_diffusion_batch(resCPriorsCheck, Vgated, lamGated, cellCheck, thetaResC);
YhatResCTest = predict_diffusion_batch(resCPriorsTest, Vgated, lamGated, cellTest, thetaResC);
% Restore the target baseline at test time (the test cell line is
% the held-out organ's cell line; all test experiments share it).
testCell = unique(cellTest);
assert(numel(testCell) == 1, 'Test set must be a single cell line.');
baselineTarget = data.baseline(:, testCell);
YhatInterceptCheck = YhatRidgeCCheck + YhatResCCheck + muCell(:, cellCheck);
YhatInterceptTest = YhatRidgeCTest + YhatResCTest + baselineTarget;

% This part prints the scores for every guess on the check set and on the test set.
% The printout splits the scores by shared drugs and unseen drugs so both can be judged.
% ---- Report ----
fprintf('\n=== Held-in check set (%d experiments) ===\n', numel(checkPos));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Mean', Pcheck, Ycheck, isSharedCheck);
score_cohort('Ridge (full)', YhatRidgeCheck, Ycheck, isSharedCheck);
score_cohort('Gated grid', YhatGatedCheck, Ycheck, isSharedCheck);
score_cohort('Ridge-Res Gated', YhatRidgeResGatedCheck, Ycheck, isSharedCheck);
for ai = 1:numel(alphas)
    score_cohort(sprintf('V1 Smooth Ridge a=%.2f', alphas(ai)), YhatSmoothCheck{ai}, Ycheck, isSharedCheck);
end
score_cohort('V2 Stacked Ridge+Gated', YhatStackedCheck, Ycheck, isSharedCheck);
score_cohort('V3 Intercept+Ridge-Res', YhatInterceptCheck, Ycheck, isSharedCheck);

fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Mean', priorsTest, Ytest, isSharedTest);
score_cohort('Ridge (full)', YhatRidgeTest, Ytest, isSharedTest);
score_cohort('Gated grid', YhatGatedTest, Ytest, isSharedTest);
score_cohort('Ridge-Res Gated', YhatRidgeResGatedTest, Ytest, isSharedTest);
for ai = 1:numel(alphas)
    score_cohort(sprintf('V1 Smooth Ridge a=%.2f', alphas(ai)), YhatSmoothTest{ai}, Ytest, isSharedTest);
end
score_cohort('V2 Stacked Ridge+Gated', YhatStackedTest, Ytest, isSharedTest);
score_cohort('V3 Intercept+Ridge-Res', YhatInterceptTest, Ytest, isSharedTest);

fprintf('\nResidual Gated theta:  ');
fprintf('%.6g ', thetaResGated);
fprintf('\nStandard Gated theta:  ');
fprintf('%.6g ', thetaGated);
fprintf('\nCentered residual theta: ');
fprintf('%.6g ', thetaResC);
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
