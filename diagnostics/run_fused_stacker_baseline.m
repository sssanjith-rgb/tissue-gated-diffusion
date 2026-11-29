% This file builds the V2 model from scratch on the Skin organ and saves its results for later use.
% It matters because every later model is judged against this one.
%
% run_fused_stacker_baseline.m
% The winning V2 Stacked Ridge + Gated Diffusion model, saved as a
% standalone baseline script. This reproduces exactly the V2 that beat
% Full Ridge on the Skin diagnostic fold (MSE 1.104940, r_all 0.2490,
% prec20 0.0937 vs Ridge 1.116166 / 0.2360 / 0.0904).
%
% What it does, on the Skin fold with a 5k fit sample:
% - Fits Full Ridge on all training experiments (lambda 10).
% - Fits standard Gated diffusion (gamma 1.0, grid mode, 2 starts).
% - Fits an out-of-fold Ridge on the training experiments excluding
%   the check set, so the check-set Ridge predictions are truly
%   out-of-fold.
% - Fits the per-gene stacking combiner on the held-in check set:
%   Y = w1 * Y_ridge + w2 * Y_diff + b, by per-gene ridge regression
%   with lambda 1.0 (penalty on w1 and w2, not the intercept).
% - Applies the combiner to the Skin test set using the Full Ridge
%   and Gated test predictions.
% - Scores Ridge, Gated and V2 Stacked on the check set and the Skin
%   test set, split All / Shared-Drug / Unseen-Drug.
% - Saves the workspace to ../results/v2_stacked_champion.mat so the
%   enhanced script can load the base predictions for comparison.
%
% Run from the scripts folder. Diagnostic-fold only; this script
% never runs the full 9-organ benchmark.

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
% This line loads the real drug response data, so the script has something to work on.

% This part holds out the Skin organ for testing and keeps the rest for training.
heldOut = 1;  % Skin
testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
% Build the leakage-free prior for this fold, then score every model on it.
% This line builds the starting guesses for this organ using training data only, so the test stays honest.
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

% Fit sample and check set, mirroring check_model_fit.m so the check
% set is disjoint from the diffusion fit sample.
% This part splits the training data into a group for fitting and a group for checking, so the check scores stay honest.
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
fprintf('V2 Stacked baseline, lambdaVar %.2f, lambdaCorr %.2f, grid mode.\n', ...
    lambdaVar, lambdaCorr);

% Cohort labels (Shared-Drug vs Unseen-Drug) for test and check sets.
% This part marks each test run as one where the drug was seen in another organ or one where it was not, so the scores can be split both ways.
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

% ---- Full Ridge (the benchmark anchor) ----
% This part fits the simple Ridge model on all the training data, so it sets the bar the other models must beat.
Xtrain = priorsTrain.';
YtrainT = Ytrain.';
WridgeFull = (Xtrain.' * Xtrain + lambdaRidge * eye(data.nGenes)) \ (Xtrain.' * YtrainT);
YhatRidgeTrain = (priorsTrain.' * WridgeFull).';
YhatRidgeTest = (priorsTest.' * WridgeFull).';
YhatRidgeCheck = (Pcheck.' * WridgeFull).';

% ---- Standard Gated diffusion (gamma 1.0, grid mode) ----
% This part fits the Gated model, which spreads each guess along the gene network before scoring it.
fprintf('\n--- Fitting standard Gated grid (gamma 1.0) ---\n');
[thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
fprintf('\nStandard Gated fit objective: %.6f\n', lossGated);
fprintf('Standard Gated theta: ');
fprintf('%.6g ', thetaGated);
fprintf('\n');

[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% ---- Out-of-fold Ridge for the check set ----
% This part fits a second Ridge model that never saw the check group, so its check scores are honest.
oofPos = setdiff(allPos, checkPos);
Xoof = priorsTrain(:, oofPos).';
YoofT = data.Y(:, trainIdx(oofPos)).';
WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(data.nGenes)) \ (Xoof.' * YoofT);
YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';

% ---- V2 Stacked Ridge + Gated Diffusion ----
% This part blends the Ridge and Gated guesses into one final guess for each gene.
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

% ---- Report ----
% This part prints the scores for each model on the check group and on the held out organ.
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

% ---- Save the champion workspace ----
% This part writes the winning model and its guesses to a file, so later scripts can load them.
savePath = fullfile('..', 'results', 'v2_stacked_champion.mat');
save(savePath, 'w1', 'w2', 'b', 'thetaGated', 'lossGated', ...
    'YhatRidgeOOFCheck', 'YhatRidgeTest', 'YhatRidgeCheck', ...
    'YhatGatedCheck', 'YhatGatedTest', ...
    'YhatStackedCheck', 'YhatStackedTest', ...
    'Ycheck', 'Ytest', 'isSharedCheck', 'isSharedTest', ...
    'lambdaRidge', 'lambdaStack', 'heldOut', 'checkPos', 'testIdx');
fprintf('\nSaved champion workspace to %s\n', savePath);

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
