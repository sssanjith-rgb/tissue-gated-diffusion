% This file tries four strengths of a setting that widens how far the guesses spread out.
% It matters because the first guesses were too flat and bunched near the middle.
%
% sweep_lambda_var.m
% Phase 2 Step 1: lambdaVar spread calibration sweep, one fold (Skin).
% Run from the scripts folder. Uses the Phase 2 trainer in scripts/,
% which takes lambdaVar as its 10th argument.
%
% For each lambdaVar in [0, 0.1, 0.5, 1.0] it fits Gated grid and
% Static grid (grid mode, which converges cleanly with exitflag 1)
% and scores them on the held-in check set and the held-out Skin
% test set. Ridge-5k and Ridge-30k are fit once for reference. The
% success gate is whether the prediction spread lifts from about
% 0.20 toward Ridge's about 0.35 and whether r_all and precision
% rise without the MSE getting much worse. A lambdaVar that lifts
% the spread and the correlation is the one to carry forward; a
% lambdaVar that pushes the MSE up a lot while the spread barely
% moves is too large.
%
% Expected runtime is about 30 minutes for the 8 diffusion fits.

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
% This line loads the real drug response data, so the script has something to work on.

% This part holds out the Skin organ for testing and keeps the rest for training.
heldOut = 1;
testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
% Build the leakage-free prior for this fold, then score every model on it.
% This line builds the starting guesses for this organ using training data only, so the test stays honest.
priorsFold = compute_fold_priors(data, heldOut);
priorsTrain = priorsFold(:, trainIdx);
priorsTest = priorsFold(:, testIdx);
Ytest = data.Y(:, testIdx);

lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVarValues = [0, 0.1, 0.5, 1.0];

% Fit sample and check set, mirroring check_model_fit.m.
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

fprintf('lambdaVar sweep, fit sample %d, check set %d, test set %d (held-out %s)\n', ...
    numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});
fprintf('lambdaVar values: ');
fprintf('%.2f ', lambdaVarValues);
fprintf('\n');

% Ridge-5k and Ridge-30k for reference, fit once.
% This part fits two plain Ridge models once, so every later score has the same two bars to beat.
Xfit = priorsTrain(:, samplePositions).';
YfitT = data.Y(:, fitIdx).';
Wridge5k = (Xfit.' * Xfit + lambdaRidge * eye(data.nGenes)) \ (Xfit.' * YfitT);
nRidge30k = 30000;
ridgePos30k = unique(round(linspace(1, numel(trainIdx), nRidge30k)));
X30k = priorsTrain(:, ridgePos30k).';
Y30k = data.Y(:, trainIdx(ridgePos30k)).';
Wridge30k = (X30k.' * X30k + lambdaRidge * eye(data.nGenes)) \ (X30k.' * Y30k);
YhatRidge5kCheck = (Pcheck.' * Wridge5k).';
YhatRidge30kCheck = (Pcheck.' * Wridge30k).';
YhatRidge5kTest = (priorsTest.' * Wridge5k).';
YhatRidge30kTest = (priorsTest.' * Wridge30k).';

% Eigendecompositions for the two gammas, shared across the sweep.
% This part breaks the gene network into its basic patterns for both settings once, so all eight fits can share them.
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
[Vstatic, lamStatic] = compute_tissue_eigendecomp(data.A, data.baseline, 0);

cellCheck = data.cellIdx(checkIdx);
cellTest = data.cellIdx(testIdx);

fprintf('\n=== Reference (lambdaVar does not apply) ===\n');
fprintf('%-18s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'RMSE', 'r_all', 'prec20', 'spread');
fprintf('--- Check set ---\n');
score_and_print('Mean', Pcheck, Ycheck);
score_and_print('Ridge-5k', YhatRidge5kCheck, Ycheck);
score_and_print('Ridge-30k', YhatRidge30kCheck, Ycheck);
fprintf('--- Test set (Skin) ---\n');
score_and_print('Mean', priorsTest, Ytest);
score_and_print('Ridge-5k', YhatRidge5kTest, Ytest);
score_and_print('Ridge-30k', YhatRidge30kTest, Ytest);

% Sweep lambdaVar for Gated grid and Static grid.
% This part runs both the Gated and the Static fit once for each strength and scores each one on the check group and the held out organ.
for li = 1:numel(lambdaVarValues)
    lv = lambdaVarValues(li);
    fprintf('\n=== lambdaVar %.2f ===\n', lv);
    fprintf('--- Fitting Gated grid ---\n');
    [thetaG, lossG] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lv);
    fprintf('--- Fitting Static grid ---\n');
    [thetaS, lossS] = train_diffusion_params(data, trainIdx, priorsTrain, 0, lambdaLoss, 'grid', tGrid, 400, 1200, lv);
    fprintf('Fit objectives: Gated grid %.6f, Static grid %.6f\n', lossG, lossS);

    YhatGCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaG);
    YhatSCheck = predict_diffusion_batch(Pcheck, Vstatic, lamStatic, cellCheck, thetaS);
    YhatGTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaG);
    YhatSTest = predict_diffusion_batch(priorsTest, Vstatic, lamStatic, cellTest, thetaS);

    fprintf('%-18s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'RMSE', 'r_all', 'prec20', 'spread');
    fprintf('--- Check set ---\n');
    score_and_print('Gated grid', YhatGCheck, Ycheck);
    score_and_print('Static grid', YhatSCheck, Ycheck);
    fprintf('--- Test set (Skin) ---\n');
    score_and_print('Gated grid', YhatGTest, Ytest);
    score_and_print('Static grid', YhatSTest, Ytest);
    fprintf('Gated grid theta:  ');
    fprintf('%.6g ', thetaG);
    fprintf('\nStatic grid theta: ');
    fprintf('%.6g ', thetaS);
    fprintf('\n');
end

fprintf('\nDone. Compare the spread and r_all across lambdaVar values.\n');

% Prints one setting's MSE, RMSE, mean correlation, precision and spread on one line.
% This small tool prints one row of scores, so the sweep results are easy to read.
function score_and_print(name, Yhat, Ytrue)
mse = mean((Yhat(:) - Ytrue(:)).^2);
rmse = sqrt(mse);
[mRall, mPrec] = mean_metrics_diag(Yhat, Ytrue);
ratio = spread_ratio(Yhat, Ytrue);
fprintf('%-18s %8.6f %8.6f %8.4f %8.4f %8.4f\n', name, mse, rmse, mRall, mPrec, ratio);
end

% Averages the per-experiment correlation and precision across all experiments.
% This small tool averages the per experiment scores into one number each.
function [mRall, mPrec] = mean_metrics_diag(Yhat, Ytrue)
nExp = size(Ytrue, 2);
rAll = zeros(nExp, 1);
prec = zeros(nExp, 1);
for j = 1:nExp
    y = Ytrue(:, j);
    yh = Yhat(:, j);
    rAll(j) = pearson_diag(yh, y);
    [~, oT] = sort(abs(y), 'descend');
    [~, oH] = sort(abs(yh), 'descend');
    prec(j) = numel(intersect(oT(1:20), oH(1:20))) / 20;
end
mRall = mean(rAll);
mPrec = mean(prec);
end

% Mean per-experiment standard deviation of the predictions divided
% by the same for the truth. Below 1 means the predictions are
% compressed toward the mean; near 1 means the spread matches.
% Mean predicted spread over mean true spread, near 1 means the spread matches.
% This small tool measures how wide the guesses spread compared with the true values.
function ratio = spread_ratio(Yhat, Ytrue)
nExp = size(Ytrue, 2);
sHat = zeros(nExp, 1);
sTrue = zeros(nExp, 1);
for j = 1:nExp
    sHat(j) = std(Yhat(:, j));
    sTrue(j) = std(Ytrue(:, j));
end
ratio = mean(sHat) / mean(sTrue);
end

% Pearson correlation between two vectors, with 0 for a flat input.
% This small tool measures how well two lists of numbers move together.
function r = pearson_diag(a, b)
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
