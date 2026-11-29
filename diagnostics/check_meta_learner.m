% This file tries two ways to blend four earlier guesses into one better guess for Skin.
% It matters because a good blend can beat each single guess on its own.
% check_meta_learner.m
% Branch D (Phase 2 Final Push): multiple fusion variants beat Full
% Ridge on the Skin diagnostic fold (V2 Stacked r_all 0.2490 and V1
% Smooth Ridge a=0.25 r_all 0.2361, both above Full Ridge 0.2360), so
% build a multi-model stacked meta-learner plus a variance-weighted
% blend, and validate both on the diagnostic fold only. The full
% 9-organ benchmark stays gated; this script never runs it.
%
% Meta-learner: per-gene ridge regression of the check-set truth on
% four base predictions (Full Ridge out-of-fold, V1 Smooth Ridge
% a=0.25, V2 Stacked, V3 Intercept+Ridge-Res) plus an intercept,
% lambda 1.0. It is fit on the held-in check set and applied to the
% Skin test set. NOTE: V2's own combiner was fit on the same check
% set, so V2's check predictions are in-sample for the meta-learner
% fit; the test-set numbers are the honest comparison, and the
% check-set meta numbers are optimistic for V2's contribution.
%
% Variance-weighted blend: per-gene weights inversely proportional
% to each base method's check-set per-gene MSE, normalized to sum
% to 1, then applied to the test set. Uses the same four base
% predictions (Ridge OOF on the check set, Full Ridge on the test
% set).
%
% Run from the scripts folder. Uses lambdaVar = 0, lambdaCorr = 0,
% and a 5k fit sample on the Skin fold, so it should run in ~10 min.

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
fprintf('Branch D meta-learner diagnostic, lambdaVar %.2f, lambdaCorr %.2f, grid mode.\n', ...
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
% Cohort labels for the check set (same rule, within the training set).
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

% This part smooths the Ridge guess through the gene network a little at a time.
% A little smoothing can clean up noise while keeping most of the plain guess.
% ---- Variant 1: Graph-Smoothed Ridge (alpha 0.25 only) ----
fprintf('\n--- Variant 1: Graph-Smoothed Ridge (alpha 0.25) ---\n');
YhatDiffRidgeCheck = predict_diffusion_batch(YhatRidgeCheck, Vgated, lamGated, cellCheck, thetaGated);
YhatDiffRidgeTest = predict_diffusion_batch(YhatRidgeTest, Vgated, lamGated, cellTest, thetaGated);
aV1 = 0.25;
YhatSmoothCheck = (1 - aV1) * YhatRidgeCheck + aV1 * YhatDiffRidgeCheck;
YhatSmoothTest = (1 - aV1) * YhatRidgeTest + aV1 * YhatDiffRidgeTest;

% This part learns a mix of Ridge and the network guess from the check set.
% It learns one mix per gene so each gene can lean on the guess that fits it best.
% ---- Variant 2: Out-of-Fold Stacked Ridge + Gated Diffusion ----
fprintf('\n--- Variant 2: Out-of-Fold Stacked Ridge + Gated ---\n');
oofPos = setdiff(allPos, checkPos);
Xoof = priorsTrain(:, oofPos).';
YoofT = data.Y(:, trainIdx(oofPos)).';
WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(data.nGenes)) \ (Xoof.' * YoofT);
YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';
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
YhatStackedTest = w1 .* YhatRidgeTest + w2 .* YhatGatedTest + b;
YhatStackedCheck = w1 .* YhatRidgeOOFCheck + w2 .* YhatGatedCheck + b;

% This part takes out each cell line average before fitting and puts it back later.
% That step keeps cell line habits from hiding the drug effect itself.
% ---- Variant 3: Per-Cell-Line Intercept + Ridge-Residual ----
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
YtrainCenteredT = YtrainCentered.';
WridgeC = (Xtrain.' * Xtrain + lambdaRidge * eye(nGenes)) \ (Xtrain.' * YtrainCenteredT);
YhatRidgeCTrain = (priorsTrain.' * WridgeC).';
YhatRidgeCCheck = (Pcheck.' * WridgeC).';
YhatRidgeCTest = (priorsTest.' * WridgeC).';
Rcentered = zeros(size(data.Y));
Rcentered(:, trainIdx) = YtrainCentered - YhatRidgeCTrain;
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
testCell = unique(cellTest);
assert(numel(testCell) == 1, 'Test set must be a single cell line.');
baselineTarget = data.baseline(:, testCell);
YhatInterceptCheck = YhatRidgeCCheck + YhatResCCheck + muCell(:, cellCheck);
YhatInterceptTest = YhatRidgeCTest + YhatResCTest + baselineTarget;

% This part fits one small blend that uses all four earlier guesses at once.
% It learns the blend on the check set and then tries it on the Skin test set.
% ---- Branch D step 1: Multi-Model Stacked Meta-Learner ----
% Fits a small ridge on the four base predictions and tests it on Skin.
% Per-gene ridge regression of the check-set truth on the four base
% predictions (Ridge OOF, V1 Smooth a=0.25, V2 Stacked, V3 Intercept)
% plus an intercept, lambda 1.0. Fit on the check set, applied to
% the test set with the Full Ridge test predictions in place of the
% OOF Ridge check predictions.
fprintf('\n--- Branch D: Multi-Model Stacked Meta-Learner ---\n');
lambdaMeta = 1.0;
betaMeta = zeros(nGenes, 5);  % [Ridge, V1, V2, V3, intercept]
for g = 1:nGenes
    Xd = [YhatRidgeOOFCheck(g, :).', YhatSmoothCheck(g, :).', ...
          YhatStackedCheck(g, :).', YhatInterceptCheck(g, :).', ...
          ones(numel(checkPos), 1)];
    y = Ycheck(g, :).';
    P = diag([lambdaMeta, lambdaMeta, lambdaMeta, lambdaMeta, 0]);
    betaMeta(g, :) = ((Xd.' * Xd + P) \ (Xd.' * y)).';
end
fprintf('Meta weights: mean Ridge %.4f, V1 %.4f, V2 %.4f, V3 %.4f, b %.4f.\n', ...
    mean(betaMeta(:, 1)), mean(betaMeta(:, 2)), mean(betaMeta(:, 3)), ...
    mean(betaMeta(:, 4)), mean(betaMeta(:, 5)));
YhatMetaCheck = betaMeta(:, 1) .* YhatRidgeOOFCheck + betaMeta(:, 2) .* YhatSmoothCheck ...
    + betaMeta(:, 3) .* YhatStackedCheck + betaMeta(:, 4) .* YhatInterceptCheck + betaMeta(:, 5);
YhatMetaTest = betaMeta(:, 1) .* YhatRidgeTest + betaMeta(:, 2) .* YhatSmoothTest ...
    + betaMeta(:, 3) .* YhatStackedTest + betaMeta(:, 4) .* YhatInterceptTest + betaMeta(:, 5);

% This part blends the four guesses by how well each one did on the check set.
% A guess that was closer on the check set gets a bigger share of the blend.
% ---- Branch D step 2: Variance-Weighted Blend ----
% Weights each base method by how well it did, then blends them.
% Per-gene weights inversely proportional to each base method's
% check-set per-gene MSE, normalized to sum to 1.
fprintf('\n--- Branch D: Variance-Weighted Blend ---\n');
baseCheck = cat(3, YhatRidgeOOFCheck, YhatSmoothCheck, YhatStackedCheck, YhatInterceptCheck);
nBase = 4;
mseGene = zeros(nGenes, nBase);
for k = 1:nBase
    mseGene(:, k) = mean((baseCheck(:, :, k) - Ycheck).^2, 2);
end
wVar = 1 ./ (mseGene + 1e-8);
wVar = wVar ./ sum(wVar, 2);
fprintf('Variance weights: mean Ridge %.4f, V1 %.4f, V2 %.4f, V3 %.4f.\n', ...
    mean(wVar(:, 1)), mean(wVar(:, 2)), mean(wVar(:, 3)), mean(wVar(:, 4)));
YhatVarCheck = zeros(size(Ycheck));
YhatVarTest = zeros(size(Ytest));
for k = 1:nBase
    YhatVarCheck = YhatVarCheck + wVar(:, k) .* baseCheck(:, :, k);
end
baseTest = cat(3, YhatRidgeTest, YhatSmoothTest, YhatStackedTest, YhatInterceptTest);
for k = 1:nBase
    YhatVarTest = YhatVarTest + wVar(:, k) .* baseTest(:, :, k);
end

% This part prints the scores for every guess on the check set and on the test set.
% The printout splits the scores by shared drugs and unseen drugs so both can be judged.
% ---- Report ----
fprintf('\n=== Held-in check set (%d experiments) ===\n', numel(checkPos));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeCheck, Ycheck, isSharedCheck);
score_cohort('V1 Smooth Ridge a=0.25', YhatSmoothCheck, Ycheck, isSharedCheck);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedCheck, Ycheck, isSharedCheck);
score_cohort('V3 Intercept+Ridge-Res', YhatInterceptCheck, Ycheck, isSharedCheck);
score_cohort('Meta-Learner', YhatMetaCheck, Ycheck, isSharedCheck);
score_cohort('Variance-Weighted Blend', YhatVarCheck, Ycheck, isSharedCheck);

fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
fprintf('%-28s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'prec20', 'spread');
score_cohort('Ridge (full)', YhatRidgeTest, Ytest, isSharedTest);
score_cohort('V1 Smooth Ridge a=0.25', YhatSmoothTest, Ytest, isSharedTest);
score_cohort('V2 Stacked Ridge+Gated', YhatStackedTest, Ytest, isSharedTest);
score_cohort('V3 Intercept+Ridge-Res', YhatInterceptTest, Ytest, isSharedTest);
score_cohort('Meta-Learner', YhatMetaTest, Ytest, isSharedTest);
score_cohort('Variance-Weighted Blend', YhatVarTest, Ytest, isSharedTest);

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
